// PRE — host bridge, the helper's side
//
// Runs on the user's own computer, in their session. Connects out to a PRE
// server that has no screen (a container), proves it holds the shared token
// and that the server does too, says what this computer can do, then runs
// the desktop tools the server asks for — one at a time — and sends back what
// they returned. A risky step is asked about through the server, in the
// conversation that wants it; this computer's own rules (~/.pre/computer.json:
// blocked apps, confirm always) are applied here, where the server cannot
// change them.
//
// Node built-ins only. See host-bridge-proto.js for the wire.

const http = require('http');
const https = require('https');
const fs = require('fs');
const path = require('path');
const proto = require('./host-bridge-proto');

const RETRY_MIN_MS = 1000;
const RETRY_MAX_MS = 30000;
const REFUSED_RETRY_MS = 60000;      // wrong token, bridge not set up: ask again, slowly
const REDESCRIBE_MS = 60000;         // look again at what this computer can do

function preVersion() {
  try { return fs.readFileSync(path.join(__dirname, '..', '..', 'VERSION'), 'utf-8').trim().slice(0, 40); } catch { return ''; }
}

/** A refusal: retrying at once would not help. */
class Refused extends Error {
  constructor(message) { super(message); this.refused = true; }
}

class HostBridgeAgent {
  /**
   * opts.url      the PRE server, e.g. http://127.0.0.1:7749
   * opts.token    the shared secret
   * opts.local    the desktop tools on this machine (tools/desktop-local)
   * opts.allow    tool names this computer's owner lets through (default: all)
   * opts.log      (line) => void
   */
  constructor(opts = {}) {
    this.url = new URL(String(opts.url || 'http://127.0.0.1:7749'));
    this.token = opts.token || '';
    this.local = opts.local || require('./tools/desktop-local');
    this.allow = Array.isArray(opts.allow) && opts.allow.length ? opts.allow.slice() : null;
    this.log = opts.log || (() => {});
    this.timeouts = { retryMin: RETRY_MIN_MS, retryMax: RETRY_MAX_MS, refused: REFUSED_RETRY_MS, redescribe: REDESCRIBE_MS, idle: proto.HEARTBEAT_MS * 3, ...(opts.timeouts || {}) };
    this.stopped = false;
    this.attached = false;
    this.session = null;       // { id, key, seq, req }
    this.queue = [];
    this.busy = false;
    this.current = null;       // { id, abort, waiting: Map<n, resolve> }
    this.confirmSeq = 0;
    this.sending = Promise.resolve();
    this._wake = null;
    this._lastHello = '';
  }

  /** Why this helper may not talk to that address, or ''. */
  static addressProblem(url) {
    let u;
    try { u = new URL(String(url)); } catch { return `"${url}" is not an address`; }
    if (u.protocol === 'https:') return '';
    if (u.protocol !== 'http:') return `"${url}" is neither http nor https`;
    if (!proto.isLoopbackHost(u.hostname)) {
      return `${u.host} is not this computer, and plain http would let anything on the way drive this desktop: use https, or a tunnel to 127.0.0.1`;
    }
    return '';
  }

  // ── HTTP ───────────────────────────────────────────────────────────────

  _request(pathname, body, headers = {}) {
    const lib = this.url.protocol === 'https:' ? https : http;
    const base = this.url.pathname.replace(/\/+$/, '');
    return lib.request({
      method: 'POST',
      hostname: this.url.hostname.replace(/^\[|\]$/g, ''),
      port: this.url.port || (this.url.protocol === 'https:' ? 443 : 80),
      path: `${base}/host-bridge/${pathname}`,
      headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': body.length, ...headers },
    });
  }

  /** POST and read a JSON answer: { status, json }. */
  _post(pathname, obj, headers) {
    const body = Buffer.isBuffer(obj) ? obj : Buffer.from(JSON.stringify(obj));
    return new Promise((resolve, reject) => {
      const req = this._request(pathname, body, headers);
      req.setTimeout(20000, () => req.destroy(new Error('the server did not answer in time')));
      req.on('error', reject);
      req.on('response', (res) => {
        const chunks = [];
        res.on('data', (c) => { if (chunks.length < 64) chunks.push(c); });
        res.on('end', () => {
          let json = null;
          try { json = JSON.parse(Buffer.concat(chunks).toString('utf-8')); } catch { /* not JSON */ }
          resolve({ status: res.statusCode, json });
        });
        res.on('error', reject);
      });
      req.end(body);
    });
  }

  // ── What this computer offers ──────────────────────────────────────────

  async describe() {
    const d = this.local.describe();
    let permissions = { accessibility: null, screenRecording: null };
    try { if (typeof this.local.permissions === 'function') permissions = await this.local.permissions(); } catch { /* unknown */ }
    const tools = this.allow ? d.tools.filter((t) => this.allow.includes(t)) : d.tools;
    const computer = tools.includes('computer') ? d.computer
      : { available: false, reason: d.computer.available ? 'the owner of this computer has not allowed the computer tool through the host bridge' : d.computer.reason };
    return { ...d, tools, computer, permissions, version: preVersion(), node: process.version };
  }

  // ── One connection ─────────────────────────────────────────────────────

  /** Connect, attach, serve until the stream ends. Resolves with why it ended. */
  async connectOnce() {
    const hostNonce = proto.nonce();
    const first = await this._post('connect', { v: proto.PROTOCOL, nonce: hostNonce });
    if (first.status === 404) throw new Refused('that PRE server has no host bridge token set, so it does not accept a desktop');
    if (first.status === 409) throw new Refused((first.json && first.json.error) || 'the server speaks another version of the host bridge');
    if (first.status !== 200 || !first.json || typeof first.json.nonce !== 'string') {
      throw new Error(`the server answered ${first.status} to the first request${first.json && first.json.error ? ` (${first.json.error})` : ''}`);
    }
    const serverNonce = first.json.nonce;
    if (!proto.same(first.json.proof, proto.serverProof(this.token, hostNonce, serverNonce))) {
      // Whatever answers on that port does not hold our token. It gets nothing.
      throw new Refused('the program answering at that address does not hold this bridge\'s token: not connecting');
    }

    const hello = await this.describe();
    this._lastHello = JSON.stringify(hello);
    const body = Buffer.from(JSON.stringify({ nonce: serverNonce, proof: proto.hostProof(this.token, serverNonce, hostNonce), hello }));

    return new Promise((resolve, reject) => {
      const req = this._request('attach', body);
      let settled = false;
      const end = (reason) => {
        if (settled) return;
        settled = true;
        clearInterval(watch);
        clearInterval(redescribe);
        this._dropSession(reason);
        resolve(reason);
      };
      let lastData = Date.now();
      const watch = setInterval(() => {
        if (this.attached && Date.now() - lastData > this.timeouts.idle) req.destroy(new Error('the server went quiet'));
      }, Math.max(250, Math.floor(this.timeouts.idle / 3)));
      const redescribe = setInterval(() => { this._redescribe().catch(() => {}); }, this.timeouts.redescribe);
      if (typeof watch.unref === 'function') watch.unref();
      if (typeof redescribe.unref === 'function') redescribe.unref();

      req.on('error', (err) => {
        if (!this.attached && !settled) { settled = true; clearInterval(watch); clearInterval(redescribe); return reject(err); }
        end(err.message);
      });
      req.on('response', (res) => {
        if (res.statusCode !== 200) {
          const chunks = [];
          res.on('data', (c) => chunks.push(c));
          res.on('end', () => {
            settled = true; clearInterval(watch); clearInterval(redescribe);
            let msg = '';
            try { msg = JSON.parse(Buffer.concat(chunks).toString('utf-8')).error || ''; } catch { /* no text */ }
            reject(res.statusCode === 401 ? new Refused(`the server did not accept this bridge's token${msg ? ` (${msg})` : ''}`) : new Error(`the server answered ${res.statusCode}${msg ? ` (${msg})` : ''}`));
          });
          return;
        }
        res.setEncoding('utf-8');
        let buf = '';
        res.on('data', (chunk) => {
          lastData = Date.now();
          buf += chunk;
          let nl;
          while ((nl = buf.indexOf('\n')) >= 0) {
            const line = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (line) this._onLine(line, serverNonce, hostNonce, req);
          }
        });
        res.on('end', () => end('the server closed the connection'));
        res.on('error', (err) => end(err.message));
      });
      this._closeStream = () => { try { req.destroy(); } catch { /* gone */ } };
      req.end(body);
    });
  }

  _onLine(line, serverNonce, hostNonce, req) {
    let msg;
    try { msg = JSON.parse(line); } catch { return; }
    if (!msg || typeof msg !== 'object') return;
    if (msg.type === 'attached') {
      this.session = { id: String(msg.session), key: proto.sessionKey(this.token, serverNonce, hostNonce), seq: 0, req };
      this.attached = true;
      this.log(`connected to ${this.url.host}`);
      return;
    }
    if (!this.attached) return;
    switch (msg.cmd) {
      case 'call':
        this.queue.push(msg);
        this._pump();
        break;
      case 'confirm': {
        const cur = this.current;
        if (cur && cur.id === msg.id) {
          const resolve = cur.waiting.get(msg.n);
          if (resolve) { cur.waiting.delete(msg.n); resolve(msg.approved === true); }
        }
        break;
      }
      case 'abort':
        this.queue = this.queue.filter((q) => q.id !== msg.id);
        if (this.current && this.current.id === msg.id) this._abortCurrent();
        break;
      case 'reset':
        try { this.local.reset(); } catch { /* nothing to re-arm */ }
        break;
      case 'done':
        try { this.local.turnDone(); } catch { /* nothing to hand back */ }
        break;
      default: // ping, and anything a newer server adds
    }
  }

  _abortCurrent() {
    const cur = this.current;
    if (!cur) return;
    try { cur.abort.abort(); } catch { /* already */ }
    // Nobody will answer a question that is still open.
    for (const [n, resolve] of cur.waiting) { cur.waiting.delete(n); resolve(false); }
  }

  _dropSession(reason) {
    const was = this.attached;
    this.attached = false;
    this.session = null;
    this.queue = [];
    this._abortCurrent();
    if (was) this.log(`disconnected: ${reason}`);
  }

  /** Send one signed, numbered event; events go out in order. */
  _send(obj) {
    const run = async () => {
      const s = this.session;
      if (!s) return false;
      const body = Buffer.from(JSON.stringify(obj));
      const seq = ++s.seq;
      try {
        const r = await this._post('event', body, {
          'x-pre-bridge-session': s.id,
          'x-pre-bridge-seq': String(seq),
          'x-pre-bridge-mac': proto.signEvent(s.key, seq, body),
        });
        return r.status === 200;
      } catch {
        return false;
      }
    };
    this.sending = this.sending.then(run, run);
    return this.sending;
  }

  async _redescribe() {
    if (!this.attached) return;
    const hello = await this.describe();
    const json = JSON.stringify(hello);
    if (json === this._lastHello) return;
    this._lastHello = json;
    await this._send({ type: 'hello', hello });
    this.log('told the server what changed on this computer');
  }

  // ── Running what the server asks for ───────────────────────────────────

  async _pump() {
    if (this.busy) return;
    this.busy = true;
    while (this.queue.length) await this._runCall(this.queue.shift());
    this.busy = false;
  }

  async _runCall(msg) {
    const tool = String(msg.tool || '');
    const started = Date.now();
    const abort = new AbortController();
    const cur = { id: msg.id, abort, waiting: new Map() };
    this.current = cur;
    let output;
    if (this.allow && !this.allow.includes(tool)) {
      output = `Error: the owner of this computer has not allowed ${tool} through the host bridge`;
    } else {
      const ctx = {
        signal: abort.signal,
        preview: msg.preview !== false,
        confirm: (detail) => new Promise((resolve) => {
          if (abort.signal.aborted || !this.attached) return resolve(false);
          const n = ++this.confirmSeq;
          cur.waiting.set(n, resolve);
          this._send({ type: 'confirm', id: msg.id, n, detail: { reason: (detail && detail.reason) || '', summary: (detail && detail.summary) || '', app: (detail && detail.app) || '' } })
            .then((ok) => { if (!ok && cur.waiting.has(n)) { cur.waiting.delete(n); resolve(false); } });
        }),
      };
      try {
        output = await this.local.run(tool, msg.args && typeof msg.args === 'object' ? msg.args : {}, ctx);
        if (typeof output !== 'string') output = JSON.stringify(output);
      } catch (err) {
        output = `Error: ${String((err && err.message) || err).split('\n')[0]}`;
      }
    }
    let recordable;
    if (tool === 'computer') { try { recordable = this.local.recordable(msg.args); } catch { /* none */ } }
    this.current = null;
    for (const [, resolve] of cur.waiting) resolve(false);
    // Names and timings only: what was on the screen stays out of the log.
    this.log(`${tool}${tool === 'computer' && msg.args && msg.args.action ? ` ${String(msg.args.action).slice(0, 24)}` : ''}: ${/^Error/.test(output) ? 'failed' : 'done'} in ${((Date.now() - started) / 1000).toFixed(1)}s`);
    if (this.attached) await this._send({ type: 'result', id: msg.id, output, recordable });
  }

  // ── Staying connected ──────────────────────────────────────────────────

  /** Connect, and reconnect when the connection ends, until stop(). */
  async run() {
    let delay = this.timeouts.retryMin;
    let lastProblem = '';
    while (!this.stopped) {
      let wait = delay;
      try {
        await this.connectOnce();
        delay = this.timeouts.retryMin;   // it worked for a while: start over quickly
        wait = delay;
        lastProblem = '';
      } catch (err) {
        const text = String(err.message || err);
        const waitingForServer = /ECONNREFUSED|ECONNRESET|ENOTFOUND|EHOSTUNREACH|socket hang up/.test(text);
        const problem = err.refused ? text : waitingForServer ? `no PRE server answers at ${this.url.host} yet` : text;
        if (problem !== lastProblem) { this.log(`not connected: ${problem}`); lastProblem = problem; }
        if (err.refused) wait = this.timeouts.refused;
        else { wait = delay; delay = Math.min(this.timeouts.retryMax, delay * 2); }
      }
      if (this.stopped) break;
      await new Promise((resolve) => {
        const t = setTimeout(resolve, wait);
        this._wake = () => { clearTimeout(t); resolve(); };
      });
      this._wake = null;
    }
  }

  stop() {
    this.stopped = true;
    if (this._closeStream) this._closeStream();
    if (this._wake) this._wake();
  }
}

module.exports = { HostBridgeAgent, Refused, preVersion };
