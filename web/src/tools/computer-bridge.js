// PRE — desktop control from a terminal
//
// The `computer` tool lives in Node (computer.js). This module makes it usable
// outside the web server, on macOS, Windows and Linux alike:
//
//   bridge mode   A long-lived process that speaks JSON lines on stdin/stdout.
//                 The CLI engine (engine/pre.m) starts one per session and
//                 forwards the model's `computer` calls to it, so element
//                 numbers and the last look at the window carry across calls.
//   direct mode   One action per command line:  pre-computer click "Save" app=Notes
//   interactive   A small prompt for trying actions by hand:  pre-computer -i
//
// Bridge protocol — one JSON object per line.
//   in   {"id":1,"cmd":"call","args":{…}}          run one computer action
//        {"id":1,"cmd":"confirm","approved":true}  answer a confirmation request
//        {"cmd":"abort"}                           stop the action that is running
//        {"cmd":"reset"}                           a new user message began
//        {"cmd":"done"}                            the turn ended: hand focus back
//        {"cmd":"describe"} · {"cmd":"quit"}
//   out  {"type":"ready","available":…,"tool":{…},"prompt":"…"}   once, at start
//        {"id":1,"type":"confirm","summary":"…","reason":"…","app":"…"}
//        {"id":1,"type":"result","ok":true,"text":"…","app":"…","image":"<base64 png>"}
// Standard output carries nothing but these lines; diagnostics go to stderr.

const readline = require('readline');
const fs = require('fs');
const os = require('os');
const path = require('path');

const ACTION_HELP = [
  'see [app]                  list the front window\'s buttons, fields and menus',
  'open <app>                 launch or switch to an app, then list its window',
  'apps                       list running apps',
  'click <element>            press a control: "Save", "[12]" or "[12] Save"',
  'type <text> element=<el>   fill a field (submit=true presses Enter)',
  'menu [path]                "File > Save As…"; no path lists the menus',
  'select <element> option=…  pick from a pop-up, list or tab group',
  'set <element> value=…      checkbox/switch on|off, slider number',
  'read [element]             read the window\'s text, or one element\'s',
  'wait <text> [seconds=…]    wait for a label to appear (gone=true: to go away)',
  'key <key>                  press a key or combo, e.g. cmd+s, ctrl+a, return',
  'run steps=\'[{…},{…}]\'      several actions in one go; stops at the first failure',
  'screenshot                 save a picture of the window and print its path',
];

// The first bare word after the action means this, so common calls read naturally.
const FIRST_POSITIONAL = {
  see: 'app', open: 'app', focus: 'app',
  click: 'element', double_click: 'element', right_click: 'element', read: 'element', set: 'element', select: 'element',
  type: 'text', menu: 'path', wait: 'text', key: 'key',
};

function computer() {
  return require('./computer');
}

/** What a front end needs to offer the tool to a model. */
function describe() {
  const c = computer();
  const spec = require('./computer-spec');
  const ui = require('./ui-automation');
  const available = c.elementControlAvailable();
  const def = spec.toolDefinition();
  return {
    available,
    reason: available ? '' : ui.unavailableReason(),
    platform: process.platform,
    tool: {
      type: 'function',
      function: {
        name: def.name,
        description: def.description,
        parameters: { type: 'object', properties: def.properties, required: def.required },
      },
    },
    prompt: spec.promptBlock(),
  };
}

/** Turn what computerUse returned into { ok, text, app, image }. */
function unwrap(result) {
  const raw = typeof result === 'string' ? result : JSON.stringify(result);
  if (!raw.startsWith('{')) return { ok: !/^Error:/.test(raw), text: raw, app: '', image: '' };
  let parsed;
  try { parsed = JSON.parse(raw); } catch { return { ok: true, text: raw, app: '', image: '' }; }
  const image = typeof parsed.screenshot === 'string' ? parsed.screenshot : '';
  let text;
  if (typeof parsed.text === 'string') {
    text = parsed.text;
  } else {
    // Coordinate actions answer with a message plus a few facts.
    const rest = { ...parsed };
    for (const k of ['screenshot', 'preview', 'message', 'action', 'highlight', 'screen']) delete rest[k];
    const facts = Object.keys(rest).length ? ` ${JSON.stringify(rest)}` : '';
    text = `${parsed.message || parsed.action || 'done'}${facts}`;
  }
  if (image) text += '\n(A screenshot of the window is attached.)';
  return { ok: !parsed.blocked && !parsed.failed && !/^Error:/.test(text), text, app: parsed.app || '', image };
}

// ── Bridge mode ────────────────────────────────────────────────────────────

/**
 * Serve the JSON-lines protocol on the given streams.
 * Returns a promise that settles when the input ends or a quit arrives.
 */
function serve({ input = process.stdin, output = process.stdout, run } = {}) {
  const exec = run || ((args, ctx) => computer().computerUse(args, ctx));
  const send = (obj) => { try { output.write(`${JSON.stringify(obj)}\n`); } catch { /* reader went away */ } };

  let current = null;               // { id, abort }
  const waiting = new Map();        // call id → resolver for a confirmation
  const queue = [];
  let busy = false;
  let closed = false;
  let finish;
  const done = new Promise((resolve) => { finish = resolve; });

  async function runCall(msg) {
    const abort = new AbortController();
    current = { id: msg.id, abort };
    const ctx = {
      signal: abort.signal,
      preview: false, // no Live View here; only pictures meant for the model are captured
      confirm: (detail) => new Promise((resolve) => {
        waiting.set(msg.id, resolve);
        send({ id: msg.id, type: 'confirm', summary: (detail && detail.summary) || '', reason: (detail && detail.reason) || '', app: (detail && detail.app) || '' });
      }),
    };
    let out;
    try {
      out = unwrap(await exec(msg.args && typeof msg.args === 'object' ? msg.args : {}, ctx));
    } catch (err) {
      out = { ok: false, text: `Error: ${String((err && err.message) || err).split('\n')[0]}`, app: '', image: '' };
    }
    waiting.delete(msg.id);
    current = null;
    send({ id: msg.id, type: 'result', ...out });
  }

  async function pump() {
    if (busy) return;
    busy = true;
    while (queue.length) await runCall(queue.shift());
    busy = false;
    if (closed) finish();
  }

  function handle(line) {
    const text = line.trim();
    if (!text) return;
    let msg;
    try { msg = JSON.parse(text); } catch { send({ type: 'error', error: 'not JSON' }); return; }
    switch (msg.cmd) {
      case 'call':
        queue.push(msg);
        pump();
        break;
      case 'confirm': {
        const resolve = waiting.get(msg.id);
        if (resolve) { waiting.delete(msg.id); resolve(msg.approved === true); }
        break;
      }
      case 'abort':
        if (current) current.abort.abort();
        // Nobody will answer a question that is still open.
        for (const [id, resolve] of waiting) { waiting.delete(id); resolve(false); }
        queue.length = 0;
        break;
      case 'reset':
        try { computer().resetSafety(); } catch { /* not loaded yet */ }
        send({ type: 'reset' });
        break;
      case 'done':
        // The turn is over: give the keyboard back to the app the user was in
        // (their terminal) and forget the element numbers of this run.
        try { computer().restoreFocus(); } catch { /* nothing to restore */ }
        send({ type: 'done' });
        break;
      case 'describe':
        send({ type: 'describe', ...describe() });
        break;
      case 'quit':
        closed = true;
        rl.close();
        break;
      default:
        send({ id: msg.id, type: 'error', error: `unknown cmd "${msg.cmd}"` });
    }
  }

  const rl = readline.createInterface({ input, terminal: false });
  rl.on('line', handle);
  // The reader closing its end (the CLI quitting) is a normal way for this to
  // end, not a crash.
  if (typeof output.on === 'function') output.on('error', () => { closed = true; rl.close(); });
  rl.on('close', () => {
    closed = true;
    if (current) current.abort.abort();
    for (const [id, resolve] of waiting) { waiting.delete(id); resolve(false); }
    if (!busy) finish();
  });

  let hello;
  try { hello = describe(); } catch (err) { hello = { available: false, reason: String(err.message || err), platform: process.platform }; }
  send({ type: 'ready', ...hello });
  return done;
}

// ── Direct and interactive modes ───────────────────────────────────────────

/** Split a command line the way a shell would: spaces separate, quotes group. */
function tokenize(line) {
  const out = [];
  let cur = '';
  let quote = '';
  let has = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quote) {
      if (ch === '\\' && quote === '"' && i + 1 < line.length && (line[i + 1] === '"' || line[i + 1] === '\\')) { cur += line[++i]; continue; }
      if (ch === quote) { quote = ''; continue; }
      cur += ch;
    } else if (ch === '"' || ch === "'") { quote = ch; has = true; } else if (/\s/.test(ch)) {
      if (has || cur) { out.push(cur); cur = ''; has = false; }
    } else cur += ch;
  }
  if (has || cur) out.push(cur);
  return out;
}

/** Words → { args, flags }.  `click Save app=Notes --yes` */
function parseWords(words) {
  const flags = {};
  const args = {};
  const bare = [];
  for (const w of words) {
    if (/^--?[a-z][a-z-]*$/i.test(w)) { flags[w.replace(/^-+/, '')] = true; continue; }
    const eq = w.match(/^([a-z_]+)=([\s\S]*)$/i);
    if (eq) args[eq[1]] = eq[2]; else bare.push(w);
  }
  if (bare.length) {
    args.action = args.action || bare.shift();
    const action = String(args.action).toLowerCase().replace(/-/g, '_');
    const key = FIRST_POSITIONAL[action];
    if (bare.length && key && args[key] === undefined) args[key] = bare.join(' ');
    else if (bare.length) return { error: `Don't know what to do with "${bare.join(' ')}". Write it as name=value.` };
  }
  if (typeof args.steps === 'string') {
    try { args.steps = JSON.parse(args.steps); } catch { return { error: 'steps must be a JSON list, e.g. steps=\'[{"action":"click","element":"New"}]\'' }; }
  }
  return { args, flags };
}

function saveImage(base64) {
  const file = path.join(os.tmpdir(), `pre-computer-${Date.now()}.png`);
  fs.writeFileSync(file, Buffer.from(base64, 'base64'));
  return file;
}

/** Ask a yes/no question on the terminal; "no" when there is nobody to ask. */
function askOnTerminal(question, { input = process.stdin, output = process.stderr } = {}) {
  if (!input.isTTY) return Promise.resolve(false);
  return new Promise((resolve) => {
    const rl = readline.createInterface({ input, output });
    rl.question(question, (answer) => { rl.close(); resolve(/^y(es)?$/i.test(answer.trim())); });
  });
}

/** Run one action and print what happened. Returns the exit code. */
async function runOne(args, { yes = false, json = false, ask = askOnTerminal, print = (s) => process.stdout.write(`${s}\n`), signal } = {}) {
  const ctx = {
    signal,
    preview: false,
    confirm: async (detail) => {
      if (yes) return true;
      const what = [detail.summary, detail.app && `in ${detail.app}`].filter(Boolean).join(' ');
      return ask(`Allow PRE to ${what || 'do this'}? ${detail.reason ? `(${detail.reason}) ` : ''}[y/N] `);
    },
  };
  let out;
  try { out = unwrap(await computer().computerUse(args, ctx)); } catch (err) { out = { ok: false, text: `Error: ${err.message}`, app: '', image: '' }; }
  let imagePath = '';
  if (out.image) { try { imagePath = saveImage(out.image); } catch { /* keep going without it */ } }
  if (json) print(JSON.stringify({ ok: out.ok, text: out.text, app: out.app, image: imagePath }));
  else print(imagePath ? `${out.text}\nScreenshot: ${imagePath}` : out.text);
  return out.ok ? 0 : 1;
}

function usage() {
  return [
    'pre-computer — operate desktop apps from a terminal (macOS, Windows, Linux)',
    '',
    'Usage:',
    '  pre-computer <action> [words] [name=value …] [--yes] [--json]',
    '  pre-computer -i            try actions one after another (element numbers stay valid)',
    '  pre-computer --describe    print the tool description as JSON',
    '  pre-computer --bridge      JSON-lines server for the PRE CLI',
    '',
    'Actions:',
    ...ACTION_HELP.map((l) => `  ${l}`),
    '',
    'Risky steps (delete, send, pay, password fields) ask first; --yes approves them.',
    'Rules live in ~/.pre/computer.json. A single command has no memory of an earlier',
    'look, so refer to elements by label ("Save"), or use -i to work with numbers.',
  ].join('\n');
}

async function interactive({ input = process.stdin, output = process.stdout } = {}) {
  const rl = readline.createInterface({ input, output, prompt: 'computer> ' });
  const say = (s) => output.write(`${s}\n`);
  say('PRE desktop control. Try: open Calculator · see · click "[5] 8" · menu · help · quit');
  let abort = null;
  rl.on('SIGINT', () => { if (abort) abort.abort(); else rl.close(); });
  rl.prompt();
  for await (const line of rl) {
    const words = tokenize(line);
    if (!words.length) { rl.prompt(); continue; }
    if (['quit', 'exit', 'q'].includes(words[0])) break;
    if (words[0] === 'help' || words[0] === '?') { say(ACTION_HELP.join('\n')); rl.prompt(); continue; }
    const parsed = parseWords(words);
    if (parsed.error) { say(parsed.error); rl.prompt(); continue; }
    abort = new AbortController();
    await runOne(parsed.args, {
      yes: !!parsed.flags.yes,
      json: !!parsed.flags.json,
      print: say,
      signal: abort.signal,
      ask: (q) => new Promise((resolve) => rl.question(q, (a) => resolve(/^y(es)?$/i.test(a.trim())))),
    });
    abort = null;
    rl.prompt();
  }
  rl.close();
  return 0;
}

/** Entry point for the pre-computer command. Returns the exit code. */
async function main(argv = process.argv.slice(2)) {
  if (argv.includes('--bridge')) {
    // Whatever a module prints must not land in the protocol stream.
    console.log = (...a) => process.stderr.write(`${a.join(' ')}\n`);
    console.info = console.log;
    process.on('SIGINT', () => { /* the CLI decides when to stop; an abort arrives as a message */ });
    await serve();
    return 0;
  }
  if (argv.includes('--describe')) {
    process.stdout.write(`${JSON.stringify(describe(), null, 2)}\n`);
    return 0;
  }
  if (argv.includes('--help') || argv.includes('-h')) { process.stdout.write(`${usage()}\n`); return 0; }
  if (argv.includes('-i') || argv.includes('--interactive') || (!argv.length && process.stdin.isTTY)) {
    return interactive();
  }
  if (!argv.length) { process.stdout.write(`${usage()}\n`); return 2; }
  const parsed = parseWords(argv);
  if (parsed.error) { process.stderr.write(`${parsed.error}\n`); return 2; }
  return runOne(parsed.args, { yes: !!parsed.flags.yes, json: !!parsed.flags.json });
}

module.exports = { serve, describe, unwrap, tokenize, parseWords, runOne, askOnTerminal, interactive, main, usage };
