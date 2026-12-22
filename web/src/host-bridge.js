// PRE — host bridge, server side
//
// A PRE server in a container has no screen. When the owner sets a token, a
// helper on the computer the container runs on (pre-host-bridge) connects
// here, says what that computer can do, and from then on the desktop tools
// run there. See host-bridge-proto.js for the wire and why it is shaped so.
//
//   configured()            a token is set: the bridge may be used
//   connected()             a helper is attached right now
//   hello()                 what that computer offers (see desktop-local.describe)
//   call(tool, args, ctx)   run one desktop tool there → the tool's result text
//   reset() / turnDone()    a new user message began / the reply is finished
//   router()                the three HTTP routes, with their own authentication
//   on('change', fn)        attached, detached, or its abilities changed

const EventEmitter = require('events');
const fs = require('fs');
const proto = require('./host-bridge-proto');
const { TOOLS } = require('./tools/desktop-local');

const events = new EventEmitter();
const ATTACH_WINDOW_MS = 30000;      // how long a connect answer may be used
const DEFAULT_CALL_MS = 180000;      // one desktop step, a batch included
const _timeouts = { call: DEFAULT_CALL_MS, heartbeat: proto.HEARTBEAT_MS };

let session = null;                  // { id, key, seq, res, hello, since, calls, beat }
const offers = new Map();            // server nonce → { hostNonce, at }
let callSeq = 0;
let lastDetach = null;               // { at, reason } — for the status text

// ── Token ──────────────────────────────────────────────────────────────────

let _tokenCache = { file: '', mtime: 0, value: '' };
/** The shared secret, or '' when the bridge is not set up. Re-read when the file changes. */
function token() {
  const env = (process.env.PRE_HOST_BRIDGE_TOKEN || '').trim();
  if (env) return proto.validToken(env) ? env : '';
  const file = proto.serverTokenFile();
  try {
    const mtime = fs.statSync(file).mtimeMs;
    if (_tokenCache.file !== file || _tokenCache.mtime !== mtime) {
      const value = proto.readTokenFile(file);
      _tokenCache = { file, mtime, value: proto.validToken(value) ? value : '' };
    }
    return _tokenCache.value;
  } catch {
    return '';
  }
}

function configured() {
  return !!token();
}
function connected() {
  return !!session;
}
function hello() {
  return session ? session.hello : null;
}

/** For /api/status and the page: no secrets, no paths. */
function status() {
  const h = hello();
  return {
    configured: configured(),
    connected: connected(),
    since: session ? session.since : null,
    os: h ? h.os : null,
    label: h ? h.label : null,
    last_disconnect: !session && lastDetach ? lastDetach : null,
  };
}

// ── What the helper says about its computer ────────────────────────────────

const str = (v, max) => (typeof v === 'string' ? v.slice(0, max) : '');
const tri = (v) => (v === true || v === false ? v : null);

/** Keep the parts PRE uses, in the shapes it expects. Returns null if unusable. */
function cleanHello(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const osName = ['macos', 'windows', 'linux'].includes(raw.os) ? raw.os : null;
  if (!osName) return null;
  const sessionOk = !!(raw.session && raw.session.ok);
  const out = {
    os: osName,
    label: str(raw.label, 80) || osName,
    version: str(raw.version, 40),
    node: str(raw.node, 40),
    session: { ok: sessionOk, reason: str(raw.session && raw.session.reason, 300) },
    tools: Array.isArray(raw.tools) ? TOOLS.filter((t) => raw.tools.includes(t)) : [],
    computer: { available: false, reason: str(raw.computer && raw.computer.reason, 400) },
    permissions: {
      accessibility: tri(raw.permissions && raw.permissions.accessibility),
      screenRecording: tri(raw.permissions && raw.permissions.screenRecording),
    },
  };
  const c = raw.computer;
  const def = c && c.tool;
  if (sessionOk && c && c.available === true && def && def.name === 'computer'
      && def.properties && typeof def.properties === 'object' && typeof c.prompt === 'string') {
    let props = null;
    try {
      const json = JSON.stringify(def.properties);
      if (json.length <= 32000) props = JSON.parse(json);
    } catch { /* not plain data */ }
    if (props) {
      out.computer = {
        available: true,
        elementControl: c.elementControl === true,
        tool: {
          name: 'computer',
          description: str(def.description, 4000),
          properties: props,
          required: Array.isArray(def.required) ? def.required.filter((r) => typeof r === 'string').slice(0, 20) : ['action'],
        },
        prompt: c.prompt.slice(0, 12000),
      };
    }
  }
  if (!out.computer.available) out.tools = out.tools.filter((t) => t !== 'computer');
  if (!sessionOk) out.tools = [];
  return out;
}

// ── The connection ─────────────────────────────────────────────────────────

function write(obj) {
  if (!session) return false;
  try { session.res.write(`${JSON.stringify(obj)}\n`); return true; } catch { return false; }
}

function detach(reason) {
  if (!session) return;
  const s = session;
  session = null;
  clearInterval(s.beat);
  for (const [, entry] of s.calls) entry.finish(`Error: the connection to the user's computer was lost during this step (${reason}). Nothing more was done there; the step may or may not have finished.`);
  s.calls.clear();
  try { s.res.end(); } catch { /* already closed */ }
  lastDetach = { at: Date.now(), reason };
  console.log(`[host-bridge] helper detached: ${reason}`);
  events.emit('change', status());
}

function readBody(req, limit) {
  return new Promise((resolve, reject) => {
    // A JSON body may already have been read by the app's parser.
    if (req.body && typeof req.body === 'object' && !Buffer.isBuffer(req.body) && req.headers['content-type'] && /json/.test(req.headers['content-type'])) {
      return resolve(Buffer.from(JSON.stringify(req.body)));
    }
    const chunks = [];
    let size = 0;
    req.on('data', (c) => {
      size += c.length;
      if (size > limit) { reject(Object.assign(new Error('too large'), { status: 413 })); req.destroy(); return; }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function parse(buf) {
  try { const v = JSON.parse(buf.toString('utf-8')); return v && typeof v === 'object' ? v : null; } catch { return null; }
}

/** The three routes. Mount at /host-bridge, outside the general API token gate. */
function router() {
  const express = require('express');
  const r = express.Router();

  // Nothing here exists until the owner sets a token.
  r.use((_req, res, next) => {
    if (!configured()) return res.status(404).json({ error: 'the host bridge is not set up on this server' });
    res.set('Cache-Control', 'no-store');
    next();
  });

  // 1. The helper sends a random number; the server proves it holds the token.
  r.post('/connect', async (req, res) => {
    let msg;
    try { msg = parse(await readBody(req, 4096)); } catch (err) { return res.status(err.status || 400).json({ error: 'bad request' }); }
    const hostNonce = msg && typeof msg.nonce === 'string' && /^[0-9a-f]{16,64}$/.test(msg.nonce) ? msg.nonce : '';
    if (!hostNonce) return res.status(400).json({ error: 'nonce required' });
    if (msg.v !== proto.PROTOCOL) {
      return res.status(409).json({ error: `this server speaks host-bridge protocol ${proto.PROTOCOL}, the helper ${msg.v}: start the helper from the same PRE version as the server` });
    }
    const now = Date.now();
    for (const [n, o] of offers) if (now - o.at > ATTACH_WINDOW_MS) offers.delete(n);
    if (offers.size > 64) return res.status(429).json({ error: 'too many connection attempts' });
    const serverNonce = proto.nonce();
    offers.set(serverNonce, { hostNonce, at: now });
    res.json({ v: proto.PROTOCOL, nonce: serverNonce, proof: proto.serverProof(token(), hostNonce, serverNonce) });
  });

  // 2. The helper proves it holds the token and says what its computer offers.
  //    The answer stays open: one JSON line per request for the helper.
  r.post('/attach', async (req, res) => {
    let msg;
    try { msg = parse(await readBody(req, 256 * 1024)); } catch (err) { return res.status(err.status || 400).json({ error: 'bad request' }); }
    const offer = msg && typeof msg.nonce === 'string' ? offers.get(msg.nonce) : null;
    if (!offer || Date.now() - offer.at > ATTACH_WINDOW_MS) return res.status(401).json({ error: 'connect first' });
    offers.delete(msg.nonce); // one use
    if (!proto.same(msg.proof, proto.hostProof(token(), msg.nonce, offer.hostNonce))) {
      console.warn('[host-bridge] a helper presented the wrong token');
      return res.status(401).json({ error: 'wrong token' });
    }
    const described = cleanHello(msg.hello);
    if (!described) return res.status(400).json({ error: 'hello missing or unreadable' });

    if (session) detach('another helper attached');
    res.writeHead(200, { 'Content-Type': 'application/x-ndjson; charset=utf-8', 'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no' });
    if (typeof res.flushHeaders === 'function') res.flushHeaders();
    try { req.socket.setTimeout(0); req.socket.setNoDelay(true); } catch { /* not a socket in tests */ }

    const id = proto.nonce();
    const mine = {
      id,
      key: proto.sessionKey(token(), msg.nonce, offer.hostNonce),
      seq: 0,
      res,
      hello: described,
      since: Date.now(),
      calls: new Map(),
      beat: null,
    };
    session = mine;
    mine.beat = setInterval(() => { if (session === mine) write({ cmd: 'ping' }); }, _timeouts.heartbeat);
    if (typeof mine.beat.unref === 'function') mine.beat.unref();
    res.on('close', () => { if (session === mine) detach('the helper closed the connection'); });
    write({ type: 'attached', session: id });
    console.log(`[host-bridge] helper attached: ${described.label}${described.computer.available ? `, computer tool (${described.computer.elementControl ? 'elements' : 'pixels'})` : ', no computer tool'}`);
    events.emit('change', status());
  });

  // 3. What the helper sends back: results, questions, a changed hello.
  r.post('/event', async (req, res) => {
    const s = session;
    if (!s || req.headers['x-pre-bridge-session'] !== s.id) return res.status(401).json({ error: 'no such session' });
    let body;
    try { body = await readBody(req, proto.MAX_EVENT_BYTES); } catch (err) { return res.status(err.status || 400).json({ error: 'bad request' }); }
    const seq = Number(req.headers['x-pre-bridge-seq']);
    if (!Number.isSafeInteger(seq) || seq <= s.seq) return res.status(401).json({ error: 'out of order' });
    if (!proto.same(req.headers['x-pre-bridge-mac'], proto.signEvent(s.key, seq, body))) return res.status(401).json({ error: 'bad signature' });
    s.seq = seq;
    const msg = parse(body);
    if (!msg) return res.status(400).json({ error: 'not JSON' });
    res.json({ ok: true });
    if (session === s) handleEvent(s, msg);
  });

  return r;
}

function handleEvent(s, msg) {
  switch (msg.type) {
    case 'result': {
      const entry = s.calls.get(msg.id);
      if (!entry) return;
      if (msg.recordable && typeof msg.recordable === 'object') entry.recordable = msg.recordable;
      entry.finish(typeof msg.output === 'string' ? msg.output : 'Error: the helper returned no result text');
      return;
    }
    case 'confirm': {
      // The helper is about to do something risky and asks, through whoever
      // is in this conversation. Nobody to ask means no.
      const entry = s.calls.get(msg.id);
      const answer = (approved) => { if (session === s) write({ cmd: 'confirm', id: msg.id, n: msg.n, approved: approved === true }); };
      if (!entry || typeof entry.ctx.confirm !== 'function') return answer(false);
      const d = msg.detail && typeof msg.detail === 'object' ? msg.detail : {};
      const detail = { reason: str(d.reason, 300), summary: str(d.summary, 300), app: str(d.app, 120) };
      Promise.resolve().then(() => entry.ctx.confirm(detail)).then(answer, () => answer(false));
      return;
    }
    case 'hello': {
      const described = cleanHello(msg.hello);
      if (described) { s.hello = described; events.emit('change', status()); }
      return;
    }
    default:
  }
}

// ── Using it ───────────────────────────────────────────────────────────────

const notConnectedText = () => (configured()
  ? 'Error: the user\'s computer is not connected right now: the PRE host bridge helper is not running there (it is started with `pre-host-bridge`, or at login once installed). Tell the user; do not retry.'
  : 'Error: this PRE has no access to the user\'s screen.');

/**
 * Run one desktop tool on the user's computer.
 *   ctx.confirm(detail) → Promise<boolean>   answers the helper's "allow this step?"
 *   ctx.signal                               Stop
 * Resolves with the tool's result text (an "Error: …" text on any failure).
 */
function call(tool, args, ctx = {}) {
  const s = session;
  if (!s) return Promise.resolve(notConnectedText());
  if (!TOOLS.includes(tool)) return Promise.resolve(`Error: "${tool}" is not a desktop tool`);
  if (!s.hello.tools.includes(tool)) {
    const why = tool === 'computer' ? s.hello.computer.reason : s.hello.session.reason;
    return Promise.resolve(`Error: ${tool} is not available on the user's computer (${s.hello.label})${why ? `: ${why}` : ''}`);
  }
  const id = ++callSeq;
  return new Promise((resolve) => {
    let done = false;
    const entry = { ctx, tool, recordable: null, finish: null };
    const onAbort = () => {
      if (session === s) write({ cmd: 'abort', id });
      entry.finish('Error: stopped by the user');
    };
    const timer = setTimeout(() => {
      if (session === s) write({ cmd: 'abort', id });
      entry.finish(`Error: the user's computer did not finish this step within ${Math.round(_timeouts.call / 1000)} seconds`);
    }, _timeouts.call);
    entry.finish = (output) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      if (ctx.signal) ctx.signal.removeEventListener('abort', onAbort);
      s.calls.delete(id);
      if (tool === 'computer') _lastRecordable = entry.recordable;
      resolve(output);
    };
    s.calls.set(id, entry);
    if (ctx.signal) {
      if (ctx.signal.aborted) return onAbort();
      ctx.signal.addEventListener('abort', onAbort, { once: true });
    }
    const sent = write({ cmd: 'call', id, tool, args: args && typeof args === 'object' ? args : {}, preview: ctx.preview !== false });
    if (!sent) entry.finish(notConnectedText());
  });
}

let _lastRecordable = null;
/** The last `computer` call there, in a replayable form. */
function recordable(args) {
  return _lastRecordable || { ...(args || {}) };
}

/** A new user message: re-arm desktop control after a failsafe stop. */
function reset() {
  write({ cmd: 'reset' });
}
/** The reply is finished: the helper hands the keyboard back. */
function turnDone() {
  write({ cmd: 'done' });
}

/** Server shutdown. */
function close() {
  detach('the server is shutting down');
  offers.clear();
}

module.exports = {
  configured, connected, hello, status, call, recordable, reset, turnDone, router, close,
  on: (name, fn) => events.on(name, fn),
  off: (name, fn) => events.off(name, fn),
  cleanHello,
  _timeouts,
  _reset() { close(); lastDetach = null; _tokenCache = { file: '', mtime: 0, value: '' }; _lastRecordable = null; events.removeAllListeners(); },
};
