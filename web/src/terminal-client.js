// PRE — terminal chat client
//
// A chat prompt for a terminal on any platform. It talks to the PRE server
// over the same WebSocket the browser uses, so the agent has every tool the
// web GUI has, including desktop control, and the two share sessions. On
// macOS the native CLI (engine/pre) is the richer terminal; this is the
// terminal for Linux and Windows, and works on macOS too.
//
//   pre-cli                      interactive chat
//   pre-cli -p "open Notes"      one message, print the answer, exit
//
// What it shows: the answer as it streams, each tool step on a dim line, and a
// y/N question whenever a step needs approval. Ctrl-C stops the current run;
// Ctrl-C at an empty prompt quits.

const readline = require('readline');
const path = require('path');
const fs = require('fs');
const os = require('os');
const { spawn } = require('child_process');
const toolOutcome = require('./tool-outcome');

const DEFAULT_PORT = Number(process.env.PRE_WEB_PORT) || 7749;
const DEFAULT_SESSION = 'cli:terminal';

// ── Options ────────────────────────────────────────────────────────────────

function parseArgs(argv) {
  const opts = {
    host: '127.0.0.1', port: DEFAULT_PORT, session: DEFAULT_SESSION, newSession: false,
    prompt: null, yes: false, start: true, color: undefined, showThinking: false, help: false,
  };
  const rest = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const value = () => {
      if (i + 1 >= argv.length) throw new Error(`${a} needs a value`);
      return argv[++i];
    };
    switch (a) {
      case '-h': case '--help': opts.help = true; break;
      case '-p': case '--prompt': opts.prompt = value(); break;
      case '--port': {
        const n = Number(value());
        if (!Number.isInteger(n) || n < 1 || n > 65535) throw new Error('--port needs a number between 1 and 65535');
        opts.port = n;
        break;
      }
      case '--host': opts.host = value(); break;
      case '--session': opts.session = value(); break;
      case '--new': opts.newSession = true; break;
      case '-y': case '--yes': opts.yes = true; break;
      case '--no-start': opts.start = false; break;
      case '--no-color': opts.color = false; break;
      case '--show-thinking': opts.showThinking = true; break;
      default:
        if (a.startsWith('-')) throw new Error(`unknown option ${a}`);
        rest.push(a);
    }
  }
  if (rest.length && opts.prompt === null) opts.prompt = rest.join(' ');
  return opts;
}

function usage() {
  return [
    'pre-cli — chat with PRE from a terminal (Linux, Windows, macOS)',
    '',
    'Usage:',
    '  pre-cli                       interactive chat',
    '  pre-cli -p "message"          send one message, print the answer, exit',
    '',
    'Options:',
    '  --port <n>        PRE server port (default: $PRE_WEB_PORT or 7749)',
    '  --host <name>     PRE server host (default: 127.0.0.1)',
    '  --session <id>    continue this session (default: cli:terminal)',
    '  --new             start a fresh session',
    '  -y, --yes         approve steps that ask for confirmation, without asking',
    '  --no-start        do not start the PRE server if it is not running',
    '  --show-thinking   print the model\'s reasoning as well as its answer',
    '  --no-color        plain output',
    '',
    'While chatting:',
    '  /new      start a fresh session        /session  show the session id',
    '  /computer desktop-control status       /help     this list',
    '  /compact  summarize the older part of this conversation to free context',
    '  /quit     leave                        Ctrl-C    stop the current run',
    '',
    'The agent can operate desktop apps (the computer tool). Steps that delete,',
    'send, pay or touch passwords ask first; with -p they are declined unless',
    'you pass --yes.',
  ].join('\n');
}

// ── Server ─────────────────────────────────────────────────────────────────

function authHeaders() {
  // Only needed when the server runs with PRE_REQUIRE_AUTH=1.
  try {
    const token = fs.readFileSync(path.join(os.homedir(), '.pre', 'auth-token'), 'utf8').trim();
    return token ? { Authorization: `Bearer ${token}` } : {};
  } catch { return {}; }
}

async function isUp(base, timeout = 2000) {
  try {
    const res = await fetch(`${base}/api/status`, { signal: AbortSignal.timeout(timeout) });
    return res.ok;
  } catch { return false; }
}

/** Make sure a PRE server answers at `base`; start one if allowed. */
async function ensureServer({ base, port, start = true, log = () => {}, wait = 45 }) {
  if (await isUp(base)) return { started: false };
  if (!start) throw new Error(`No PRE server is answering at ${base}. Start it (node server.js), or drop --no-start.`);
  log(`Starting the PRE server on port ${port}…`);
  const logDir = path.join(os.homedir(), '.pre', 'logs');
  let out = 'ignore';
  try {
    fs.mkdirSync(logDir, { recursive: true });
    out = fs.openSync(path.join(logDir, 'server-cli.log'), 'a');
  } catch { /* run without a log */ }
  const child = spawn(process.execPath, [path.join(__dirname, '..', 'server.js')], {
    detached: true,
    stdio: ['ignore', out, out],
    cwd: path.join(__dirname, '..'),
    env: { ...process.env, PRE_WEB_PORT: String(port), PRE_CWD: process.env.PRE_CWD || process.cwd() },
    windowsHide: true,
  });
  child.unref();
  for (let i = 0; i < wait * 2; i++) {
    if (await isUp(base, 1000)) return { started: true, pid: child.pid };
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error(`The PRE server did not come up within ${wait} seconds (see ~/.pre/logs/server-cli.log).`);
}

// ── What a tool step looks like on one line ────────────────────────────────

function brief(value, max = 70) {
  const s = String(value === undefined || value === null ? '' : value).replace(/\s+/g, ' ').trim();
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}

function describeTool(name, args = {}) {
  const a = args || {};
  if (name === 'computer') {
    const action = a.action || '?';
    if (action === 'run') {
      const n = Array.isArray(a.steps) ? a.steps.length : 0;
      return `computer: ${n || 'several'} step${n === 1 ? '' : 's'}${a.app ? ` · ${a.app}` : ''}`;
    }
    const what = a.element || a.path || a.key || (action === 'wait' ? a.text : '') || '';
    return `computer: ${action}${what ? ` ${brief(what, 50)}` : ''}${a.app ? ` · ${a.app}` : ''}`;
  }
  const main = a.command || a.path || a.query || a.url || a.action || a.name || a.title || '';
  return main ? `${name}: ${brief(main)}` : name;
}

/** One line saying how a tool step went: { failed, line }. */
function summarizeResult(output, status = 'done', serverSaysFailed = false) {
  const lines = String(output || '').split('\n').map((l) => l.trim()).filter(Boolean);
  // A batch of desktop steps lists them "1. …"; say where it stopped, or how far it got.
  const failedStep = lines.find((l) => /^\d+\. Error:/.test(l));
  if (failedStep) return { failed: true, line: brief(`step ${failedStep.replace(/^(\d+)\. Error:/, '$1 failed:')}`, 150) };
  const steps = lines.filter((l) => /^\d+\. /.test(l));
  if (steps.length > 1) return { failed: false, line: brief(`${steps.length} steps done — ${steps[steps.length - 1].replace(/^\d+\. /, '')}`, 150) };
  const first = lines[0] || status;
  return { failed: status !== 'done' || serverSaysFailed === true || toolOutcome.failed(first), line: brief(first, 150) };
}

/** The question to put to the user for a confirm_request. */
function describeConfirm(msg) {
  const c = msg.args && msg.args._confirm;
  if (c) {
    return {
      ask: `PRE wants to ${c.summary || 'take a step that needs your approval'}${c.app ? ` in ${c.app}` : ''}`,
      why: c.reason ? String(c.reason).replace(/[.\s]+$/, '') : '',
    };
  }
  const args = { ...(msg.args || {}) };
  delete args._confirm;
  const shown = Object.keys(args).length ? ` ${brief(JSON.stringify(args), 120)}` : '';
  return { ask: `PRE wants to run ${msg.tool}${shown}`, why: '' };
}

// ── Client ─────────────────────────────────────────────────────────────────

class TerminalClient {
  /**
   * @param {object} o
   * @param {string} o.url        ws://host:port
   * @param {string} o.base       http://host:port
   * @param {object} [o.output]   writable (default stdout)
   * @param {Function} [o.ask]    async (question) => boolean, for confirmations
   * @param {Function} [o.WebSocket] the `ws` class (tests may substitute)
   */
  constructor(o) {
    this.url = o.url;
    this.base = o.base;
    this.out = o.output || process.stdout;
    this.ask = o.ask || (async () => false);
    this.WS = o.WebSocket || require('ws');
    this.yes = !!o.yes;
    this.showThinking = !!o.showThinking;
    const color = o.color !== undefined ? o.color : !!(this.out.isTTY && !process.env.NO_COLOR);
    this.c = color
      ? { dim: '\x1b[2m', yellow: '\x1b[33m', red: '\x1b[31m', green: '\x1b[32m', bold: '\x1b[1m', reset: '\x1b[0m' }
      : { dim: '', yellow: '', red: '', green: '', bold: '', reset: '' };
    this.sessionId = o.session || DEFAULT_SESSION;
    this.ws = null;
    this.running = false;
    this.midLine = false;      // answer text is on the current line
    this.thinking = false;
    this.answer = '';
    this._finish = null;
    this.onClose = null;
  }

  write(text) { this.out.write(text); }

  /** Start a fresh line if the answer left the cursor mid-line. */
  freshLine() {
    if (this.midLine) { this.write('\n'); this.midLine = false; }
  }

  note(text, colour = 'dim') {
    this.freshLine();
    this.write(`${this.c[colour]}  ${text}${this.c.reset}\n`);
  }

  connect() {
    return new Promise((resolve, reject) => {
      // No Origin header: the server treats that as a local non-browser client.
      const ws = new this.WS(this.url);
      let opened = false;
      ws.on('open', () => {
        opened = true;
        this.ws = ws;
        ws.send(JSON.stringify({ type: 'switch_session', sessionId: this.sessionId }));
        resolve();
      });
      ws.on('message', (raw) => {
        let msg;
        try { msg = JSON.parse(raw.toString()); } catch { return; }
        this.handle(msg);
      });
      ws.on('error', (err) => { if (!opened) reject(new Error(`Could not reach the PRE server at ${this.url}: ${err.message}`)); });
      ws.on('close', () => {
        this.ws = null;
        if (this.running) this.endRun({ ok: false, error: 'The connection to the PRE server closed.' });
        if (this.onClose) this.onClose();
      });
    });
  }

  close() {
    if (this.ws) { try { this.ws.close(); } catch { /* already closed */ } }
  }

  async newSession() {
    const res = await fetch(`${this.base}/api/sessions/new`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeaders() },
      body: JSON.stringify({ project: 'cli', channel: 'terminal' }),
    });
    if (!res.ok) throw new Error(`The server refused to start a session (HTTP ${res.status}).`);
    const { id } = await res.json();
    this.sessionId = id;
    if (this.ws) this.ws.send(JSON.stringify({ type: 'switch_session', sessionId: id }));
    return id;
  }

  /** Send one message; resolves with { ok, text, aborted, error } when the run ends. */
  send(content) {
    if (!this.ws) return Promise.resolve({ ok: false, error: 'Not connected to the PRE server.' });
    if (this.running) return Promise.resolve({ ok: false, error: 'A run is already in progress.' });
    this.running = true;
    this.answer = '';
    this.thinking = false;
    return new Promise((resolve) => {
      this._finish = resolve;
      this.ws.send(JSON.stringify({ type: 'message', sessionId: this.sessionId, content }));
    });
  }

  /** Ask the server to stop the current run. */
  stop() {
    if (this.ws && this.running) {
      this.ws.send(JSON.stringify({ type: 'cancel' }));
      this.note('stopping…', 'yellow');
      return true;
    }
    return false;
  }

  endRun(result) {
    this.freshLine();
    this.running = false;
    const finish = this._finish;
    this._finish = null;
    if (finish) finish({ text: this.answer, ...result });
  }

  handle(msg) {
    switch (msg.type) {
      case 'token':
        if (!this.running || !msg.content) break;
        if (this.thinking) { this.thinking = false; if (this.showThinking) this.write(`${this.c.reset}\n`); }
        this.answer += msg.content;
        this.write(msg.content);
        this.midLine = !msg.content.endsWith('\n');
        break;
      case 'thinking':
        if (!this.running || !msg.content) break;
        if (this.showThinking) {
          if (!this.thinking) this.write(this.c.dim);
          this.write(msg.content);
          this.midLine = !msg.content.endsWith('\n');
        }
        this.thinking = true;
        break;
      case 'tool_call':
        if (!this.running) break;
        if (this.thinking && this.showThinking) this.write(this.c.reset);
        this.thinking = false;
        this.note(`[${describeTool(msg.name, msg.args)}]`);
        break;
      case 'tool_result': {
        if (!this.running) break;
        // Desktop steps say what happened; other tools only when they fail.
        const { failed, line } = summarizeResult(msg.output, msg.status || 'done', msg.failed);
        if (msg.name === 'computer' || failed) this.note(`${failed ? '✗' : '→'} ${line}`, failed ? 'yellow' : 'dim');
        break;
      }
      case 'confirm_request':
        this.confirm(msg);
        break;
      case 'context_compacted':
        if (this.running && !msg.forced) this.note(`[context was getting full: ${msg.summarized} earlier messages summarized]`);
        break;
      case 'error': {
        // An error ends the run: when a reply fails (the model cannot be
        // reached, say) the server sends this and no `done` after it. Waiting
        // for one left `pre-cli -p` hanging and the prompt never coming back.
        const message = msg.message || 'the server reported a problem';
        this.note(`Error: ${message}`, 'red');
        if (this.running) {
          this.lastError = null;
          this.endRun({ ok: false, aborted: false, error: message });
        }
        break;
      }
      case 'done': {
        if (!this.running) break;
        const pct = msg.context && Number.isFinite(msg.context.pct) ? `context ${msg.context.pct}%` : '';
        const tokens = msg.stats && msg.stats.eval_count ? `${msg.stats.eval_count} tokens` : '';
        const line = [msg.aborted ? 'stopped' : '', tokens, pct].filter(Boolean).join(' · ');
        if (line) this.note(line);
        const error = this.lastError;
        this.lastError = null;
        this.endRun({ ok: !error && !msg.aborted, aborted: !!msg.aborted, error });
        break;
      }
      default:
        break; // history, titles, pictures for the browser's Live View, …
    }
  }

  async confirm(msg) {
    const { ask, why } = describeConfirm(msg);
    let approved = false;
    if (this.yes) {
      approved = true;
      this.note(`${ask} — approved (--yes)`, 'yellow');
    } else {
      this.freshLine();
      this.write(`${this.c.yellow}  ${ask}${this.c.reset}\n`);
      if (why) this.write(`${this.c.dim}  Why it asks: ${why}${this.c.reset}\n`);
      try { approved = !!(await this.ask(`${this.c.dim}  [allow? y/N — 60 s to answer] ${this.c.reset}`)); } catch { approved = false; }
      if (!approved) this.note('[declined]');
    }
    if (this.ws) this.ws.send(JSON.stringify({ type: 'confirm', id: msg.id, approved }));
  }
}

// ── Front ends ─────────────────────────────────────────────────────────────

function computerStatus() {
  try {
    const d = require('./tools/computer-bridge').describe();
    return d.available
      ? 'Desktop control: available on this machine. The agent reads an app\'s buttons, fields and menus and acts on them by name.\nRules: ~/.pre/computer.json   Try by hand: pre-computer -i'
      : `Desktop control: not available on this machine — ${d.reason}.`;
  } catch (err) {
    return `Desktop control: could not be checked (${err.message}).`;
  }
}

async function interactive(client, { input = process.stdin, output = process.stdout } = {}) {
  const rl = readline.createInterface({ input, output, prompt: `${client.c.bold}pre>${client.c.reset} ` });
  let pendingAnswer = null; // resolver for a y/N question
  client.ask = (question) => new Promise((resolve) => {
    output.write(question);
    pendingAnswer = resolve;
    // The server gives up after 60 s and treats that as no.
    setTimeout(() => { if (pendingAnswer === resolve) { pendingAnswer = null; output.write('\n'); resolve(false); } }, 60000).unref();
  });
  let closing = false;
  client.onClose = () => { if (!closing) { client.note('The PRE server went away.', 'red'); rl.close(); } };

  rl.on('SIGINT', () => {
    if (pendingAnswer) { const r = pendingAnswer; pendingAnswer = null; output.write('\n'); r(false); client.stop(); return; }
    if (client.stop()) return;
    rl.close();
  });

  output.write(`${client.c.dim}  PRE terminal — session ${client.sessionId}. /help for commands, Ctrl-C stops a run.${client.c.reset}\n`);
  rl.prompt();
  for await (const raw of rl) {
    const line = raw.trim();
    if (pendingAnswer) {
      const r = pendingAnswer;
      pendingAnswer = null;
      r(/^y(es)?$/i.test(line));
      continue;
    }
    if (client.running) continue; // typed while the agent works: ignored
    if (!line) { rl.prompt(); continue; }
    if (line === '/quit' || line === '/exit') break;
    if (line === '/help') { output.write(`${usage()}\n`); rl.prompt(); continue; }
    if (line === '/session') { output.write(`  ${client.sessionId}\n`); rl.prompt(); continue; }
    if (line === '/computer') { output.write(`${computerStatus().replace(/^/gm, '  ')}\n`); rl.prompt(); continue; }
    if (line === '/new') {
      try { output.write(`  New session: ${await client.newSession()}\n`); } catch (err) { client.note(err.message, 'red'); }
      rl.prompt();
      continue;
    }
    // /compact is answered by the server, as a reply to this message
    if (line.startsWith('/') && !/^\/compact$/i.test(line)) { output.write('  Unknown command. /help lists them.\n'); rl.prompt(); continue; }
    // Not awaited: the loop must keep reading, to answer y/N questions.
    client.send(line).then((result) => {
      if (result.error && !result.aborted) client.note(result.error, 'red');
      if (!closing) rl.prompt();
    });
  }
  closing = true;
  rl.close();
  client.close();
  return 0;
}

async function main(argv = process.argv.slice(2)) {
  let opts;
  try { opts = parseArgs(argv); } catch (err) { process.stderr.write(`pre-cli: ${err.message}\n\n${usage()}\n`); return 2; }
  if (opts.help) { process.stdout.write(`${usage()}\n`); return 0; }

  const base = `http://${opts.host}:${opts.port}`;
  const local = ['127.0.0.1', 'localhost', '::1'].includes(opts.host);
  const started = await ensureServer({
    base, port: opts.port, start: opts.start && local,
    log: (m) => process.stderr.write(`  ${m}\n`),
  });
  if (started.started) process.stderr.write(`  PRE server started (pid ${started.pid}); it keeps running after you leave.\n`);
  // The server can be up while the model behind it is not.
  try {
    const status = await (await fetch(`${base}/api/status`, { signal: AbortSignal.timeout(3000) })).json();
    if (status && status.backend === false) {
      process.stderr.write('  The model backend is not answering yet. Start Ollama (or run the PRE launcher) if replies fail.\n');
    }
  } catch { /* the chat itself will report a problem */ }

  const client = new TerminalClient({
    url: `ws://${opts.host}:${opts.port}`, base, session: opts.session,
    yes: opts.yes, showThinking: opts.showThinking, color: opts.color,
  });
  await client.connect();
  if (opts.newSession) await client.newSession();

  if (opts.prompt !== null) {
    // One message. Nobody is asked anything: a step that needs approval is
    // declined unless --yes was given.
    const onInt = () => { if (!client.stop()) process.exit(130); };
    process.on('SIGINT', onInt);
    const result = await client.send(opts.prompt);
    process.removeListener('SIGINT', onInt);
    client.close();
    if (result.error) process.stderr.write(`pre-cli: ${result.error}\n`);
    return result.ok ? 0 : 1;
  }
  return interactive(client);
}

module.exports = { parseArgs, usage, describeTool, describeConfirm, summarizeResult, TerminalClient, ensureServer, interactive, main, DEFAULT_SESSION };
