// PRE — Checkride.
//
// Tests a model on the owner's own past work before it is trusted with new work.
//
//   build()   reads past sessions and turns them into test cases
//             (src/checkride-cases.js), including squawks: moments where the
//             owner corrected PRE.
//   start()   replays cases against a model. The conversation up to a step is
//             sent as it was recorded; the model's next step is compared, in
//             code, with the step that was taken (src/checkride-score.js).
//             No tool is run, so nothing is sent, changed or deleted.
//   ratings   one score per kind of work, per model, from the latest result of
//             every case. The router and the approval prompt read them.
//   logbook   what the last run found, for the morning card.
//
// Everything is kept in ~/.pre/checkride. History from other harnesses is read
// only when the owner turns that source on, is used as tests and never as
// training data, and is replayed only against a model on this machine or
// network unless the owner allows otherwise.

'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const https = require('https');
const readline = require('readline');

const { PRE_DIR, SESSIONS_DIR, MODEL } = require('./constants');
const scoring = require('./checkride-score');
const caseLib = require('./checkride-cases');

const { KINDS, KIND_LABEL, PASS } = scoring;

// ── Settings ─────────────────────────────────────────────────────────────────

const DEFAULTS = {
  sources: { pre: true, claude_code: false, codex: false },
  max_cases: 150,        // test cases kept
  history_days: 120,     // how far back to read
  quick_sample: 12,      // cases in a quick run (one attempt each)
  full_sample: 60,       // cases in a full run
  repeats: 2,            // attempts per case in a full run
  nightly: { enabled: false, hour: 2 },
  ask_first: { enabled: false, below: 60 },
  hand_off: { enabled: false, below: 50 },
  allow_remote: false,   // replay against a model that is not on this machine or network
};

const RATED = 70;        // a kind of work at or above this is "rated"
const LOW = 50;          // below this the model should not work alone
const MIN_CASES = 3;     // cases needed before a kind of work has a rating
const RESULT_MAX_AGE_MS = 45 * 24 * 3600 * 1000;
const ATTEMPT_TIMEOUT_MS = 180000;
const MAX_FILES_PER_SOURCE = 40;
const ANSWER_TOKENS = 4096;
const INTERNAL_TOOLS = new Set(['request_tools', 'task_state']);
// Tools that change things, and so are worth asking about where the model is not rated.
const ASK_TOOLS = new Set(['bash', 'file_write', 'file_edit', 'applescript', 'powershell_script']);

// ── Things tests replace ─────────────────────────────────────────────────────

const _deps = {
  streamChat: (opts) => require('./ollama').streamChat(opts),
  parseTextToolCalls: (text) => require('./ollama').parseTextToolCalls(text),
  runWithProviderOverride: (provider, fn) => require('./ollama').runWithProviderOverride(provider, fn),
  getProvider: () => require('./connections').getProvider(),
  buildSystemPrompt: (cwd) => require('./context').buildSystemPrompt(cwd),
  buildToolDefs: (opts) => require('./tools-defs').buildToolDefs(opts),
  contextTokens: () => require('./context-window').current(),
  isLocalHost: (host) => require('./context-window').isLocalHost(host),
  estimateTokens: (messages) => require('./compression').estimateMessageTokens(messages),
  slots: () => require('./inference-queue').slotManager,
  aliases: () => require('./tools').ALIASES,
  loadedModels: (provider) => loadedModels(provider),
  now: () => Date.now(),
  sessionsDir: () => SESSIONS_DIR,
  claudeDir: () => path.join(process.env.CLAUDE_CONFIG_DIR || path.join(os.homedir(), '.claude'), 'projects'),
  codexDir: () => path.join(process.env.CODEX_HOME || path.join(os.homedir(), '.codex'), 'sessions'),
};
const _timeouts = { attempt: ATTEMPT_TIMEOUT_MS };

let _dir = null;
function dir() { return _dir || path.join(PRE_DIR, 'checkride'); }
function file(name) { return path.join(dir(), name); }

function readJson(name, fallback) {
  try { return JSON.parse(fs.readFileSync(file(name), 'utf-8')); } catch { return fallback; }
}
function writeJson(name, value) {
  fs.mkdirSync(dir(), { recursive: true });
  const target = file(name);
  const tmp = target + '.tmp';
  fs.writeFileSync(tmp, JSON.stringify(value));
  fs.renameSync(tmp, target);
}

class CheckrideError extends Error {
  constructor(message, status = 400) { super(message); this.status = status; }
}

// ── Settings: read, change ───────────────────────────────────────────────────

function clampInt(v, min, max, fallback) {
  const n = parseInt(v, 10);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

function normalizeConfig(raw) {
  const r = raw && typeof raw === 'object' ? raw : {};
  const sub = (k) => (r[k] && typeof r[k] === 'object' ? r[k] : {});
  return {
    sources: {
      pre: sub('sources').pre !== false,
      claude_code: sub('sources').claude_code === true,
      codex: sub('sources').codex === true,
    },
    max_cases: clampInt(r.max_cases, 10, 1000, DEFAULTS.max_cases),
    history_days: clampInt(r.history_days, 1, 3650, DEFAULTS.history_days),
    quick_sample: clampInt(r.quick_sample, 3, 100, DEFAULTS.quick_sample),
    full_sample: clampInt(r.full_sample, 5, 1000, DEFAULTS.full_sample),
    repeats: clampInt(r.repeats, 1, 5, DEFAULTS.repeats),
    nightly: { enabled: sub('nightly').enabled === true, hour: clampInt(sub('nightly').hour, 0, 23, DEFAULTS.nightly.hour) },
    ask_first: { enabled: sub('ask_first').enabled === true, below: clampInt(sub('ask_first').below, 1, 100, DEFAULTS.ask_first.below) },
    hand_off: { enabled: sub('hand_off').enabled === true, below: clampInt(sub('hand_off').below, 1, 100, DEFAULTS.hand_off.below) },
    allow_remote: r.allow_remote === true,
  };
}

let _configCache = null;
function getConfig() {
  if (!_configCache) _configCache = normalizeConfig(readJson('config.json', {}));
  return _configCache;
}

function setConfig(patch) {
  const cur = getConfig();
  const p = patch && typeof patch === 'object' ? patch : {};
  const merged = { ...cur, ...p };
  for (const k of ['sources', 'nightly', 'ask_first', 'hand_off']) {
    merged[k] = { ...cur[k], ...(p[k] && typeof p[k] === 'object' ? p[k] : {}) };
  }
  const next = normalizeConfig(merged);
  const sourcesChanged = JSON.stringify(next.sources) !== JSON.stringify(cur.sources)
    || next.history_days !== cur.history_days || next.max_cases !== cur.max_cases;
  writeJson('config.json', next);
  _configCache = next;
  if (sourcesChanged) state.stale = true;
  return next;
}

// ── The model under test ─────────────────────────────────────────────────────

function hostIsLocal(baseUrl) {
  try {
    return !!_deps.isLocalHost(new URL(String(baseUrl)).hostname);
  } catch {
    return false;
  }
}

/** Name a provider setting: which model, and whether it runs on this machine or network. */
function describeProvider(p) {
  const provider = p || {};
  const type = provider.type || 'ollama';
  let model;
  if (type === 'ollama') model = provider.model || MODEL;
  else if (type === 'llamacpp' || type === 'tinygrad') {
    model = path.basename(String(provider.model_path || provider.model || type)).replace(/\.gguf$/i, '') || type;
  } else model = provider.model || provider.deployment || type;
  const local = type === 'ollama' || type === 'llamacpp' || type === 'tinygrad' || hostIsLocal(provider.base_url);
  return { key: `${type}:${model}`, label: String(model), type, model: String(model), local };
}

function currentModel() {
  return describeProvider(_deps.getProvider());
}

function getJson(url, timeoutMs = 2500) {
  return new Promise((resolve) => {
    let u;
    try { u = new URL(url); } catch { resolve(null); return; }
    const lib = u.protocol === 'https:' ? https : http;
    const req = lib.get(u, { timeout: timeoutMs }, (res) => {
      let body = '';
      res.setEncoding('utf-8');
      res.on('data', (c) => { if (body.length < 2000000) body += c; });
      res.on('end', () => { try { resolve(JSON.parse(body)); } catch { resolve(null); } });
    });
    req.on('timeout', () => req.destroy());
    req.on('error', () => resolve(null));
  });
}

/**
 * Models the active server already has in memory. Asking for any other model
 * would make the server load it, which is the owner's decision, not ours.
 * @returns {Promise<Array<{ model: string, ctx: number|null }>>}
 */
async function loadedModels(provider) {
  const p = provider || {};
  const type = p.type || 'ollama';
  if (type === 'ollama') {
    const port = parseInt(process.env.PRE_PORT || '11434', 10);
    const ps = await getJson(`http://127.0.0.1:${port}/api/ps`);
    return ((ps && ps.models) || []).map(m => ({ model: m.name || m.model, ctx: m.context_length || null })).filter(m => m.model);
  }
  if (type === 'openai' && hostIsLocal(p.base_url)) {
    // LM Studio lists what is loaded, with the window each was loaded with.
    let origin;
    try { origin = new URL(p.base_url).origin; } catch { return []; }
    const list = await getJson(`${origin}/api/v0/models`);
    return ((list && list.data) || [])
      .filter(m => m.state === 'loaded' && m.type !== 'embeddings')
      .map(m => ({ model: m.id, ctx: m.loaded_context_length || null }));
  }
  return [];
}

/** The models a run can be pointed at without loading anything. */
async function candidates() {
  const provider = _deps.getProvider();
  const cur = describeProvider(provider);
  const out = [{ ...cur, current: true, ctx: null }];
  let loaded = [];
  try { loaded = await _deps.loadedModels(provider); } catch { loaded = []; }
  for (const m of loaded) {
    if (m.model === cur.model) { out[0].ctx = m.ctx; continue; }
    if (/embed/i.test(m.model)) continue;
    out.push({ key: `${cur.type}:${m.model}`, label: m.model, type: cur.type, model: m.model, local: cur.local, current: false, ctx: m.ctx });
  }
  return out;
}

async function resolveTarget(modelKey) {
  const list = await candidates();
  const cur = list[0];
  const found = !modelKey || modelKey === cur.key ? cur : list.find(c => c.key === modelKey);
  if (!found) {
    throw new CheckrideError('That model is not loaded. Load it in your model server first; a checkride never loads a model itself.', 400);
  }
  let ctx = found.ctx;
  if (!ctx) { try { ctx = _deps.contextTokens(); } catch { ctx = null; } }
  return { ...found, ctx: ctx || 8192, provider: _deps.getProvider() };
}

function callModel(target, opts) {
  if (target.current) return _deps.streamChat(opts);
  if (target.type === 'ollama') return _deps.streamChat({ ...opts, model: target.model });
  return _deps.runWithProviderOverride({ ...target.provider, model: target.model }, () => _deps.streamChat(opts));
}

// ── Reading history ──────────────────────────────────────────────────────────

function clipDeep(value, max) {
  if (typeof value === 'string') return value.length > max ? value.slice(0, max) : value;
  if (Array.isArray(value)) return value.slice(0, 60).map(v => clipDeep(v, max));
  if (value && typeof value === 'object') {
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = clipDeep(v, max);
    return out;
  }
  return value;
}

/** Keep only what case building needs from a Claude Code line; long text is cut. */
function slimClaudeEntry(o) {
  if (!o || (o.type !== 'user' && o.type !== 'assistant') || !o.message) return null;
  const content = o.message.content;
  let slim;
  if (typeof content === 'string') slim = content.slice(0, 12000);
  else if (Array.isArray(content)) {
    slim = [];
    for (const b of content) {
      if (!b || typeof b !== 'object') continue;
      if (b.type === 'text') slim.push({ type: 'text', text: String(b.text || '').slice(0, 12000) });
      else if (b.type === 'tool_use') slim.push({ type: 'tool_use', id: b.id, name: b.name, input: clipDeep(b.input, 6000) });
      else if (b.type === 'tool_result') {
        const text = typeof b.content === 'string' ? b.content
          : Array.isArray(b.content) ? b.content.map(x => (x && x.text) || '').join('\n') : '';
        slim.push({ type: 'tool_result', tool_use_id: b.tool_use_id, is_error: !!b.is_error, content: text.slice(0, 5000) });
      }
    }
  } else return null;
  return {
    type: o.type, isSidechain: !!o.isSidechain, isMeta: !!o.isMeta, isCompactSummary: !!o.isCompactSummary,
    cwd: o.cwd, timestamp: o.timestamp, message: { content: slim },
  };
}

function slimCodexEntry(o) {
  if (!o || !o.payload || typeof o.payload !== 'object') return null;
  if (o.type === 'session_meta' || o.type === 'turn_context') return { type: o.type, timestamp: o.timestamp, payload: { cwd: o.payload.cwd } };
  if (o.type !== 'response_item') return null;
  const p = o.payload;
  const keep = { type: p.type, role: p.role, name: p.name, call_id: p.call_id, id: p.id };
  if (p.content !== undefined) keep.content = clipDeep(p.content, 12000);
  if (p.arguments !== undefined) keep.arguments = String(p.arguments).slice(0, 20000);
  if (p.input !== undefined) keep.input = clipDeep(p.input, 20000);
  if (p.output !== undefined) keep.output = clipDeep(p.output, 5000);
  if (p.action !== undefined) keep.action = clipDeep(p.action, 6000);
  return { type: o.type, timestamp: o.timestamp, payload: keep };
}

/**
 * Read a .jsonl file line by line, keeping what `pick` returns for each line.
 * `quick` is a cheap test on the raw line so that large lines of no interest
 * are never parsed.
 */
function readLines(filePath, { quick, pick, signal }) {
  return new Promise((resolve) => {
    const out = [];
    let stream;
    try { stream = fs.createReadStream(filePath, { encoding: 'utf-8' }); } catch { resolve(out); return; }
    const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });
    const done = () => resolve(out);
    stream.on('error', done);
    rl.on('line', (line) => {
      if (signal && signal.aborted) { rl.close(); stream.destroy(); return; }
      if (!line || (quick && !quick(line))) return;
      let o;
      try { o = JSON.parse(line); } catch { return; }
      const kept = pick ? pick(o) : o;
      if (kept) out.push(kept);
    });
    rl.on('close', done);
  });
}

function listFiles(root, { match, maxDepth, since }) {
  const found = [];
  const walk = (d, depth) => {
    let entries;
    try { entries = fs.readdirSync(d, { withFileTypes: true }); } catch { return; }
    for (const e of entries) {
      const full = path.join(d, e.name);
      if (e.isDirectory()) { if (depth < maxDepth) walk(full, depth + 1); continue; }
      if (!e.isFile() || !match(e.name)) continue;
      try {
        const st = fs.statSync(full);
        if (st.mtimeMs >= since) found.push({ path: full, mtime: st.mtimeMs, size: st.size });
      } catch { /* gone */ }
    }
  };
  walk(root, 0);
  return found.sort((a, b) => b.mtime - a.mtime);
}

function sourceFiles(config = getConfig()) {
  const since = _deps.now() - config.history_days * 24 * 3600 * 1000;
  return {
    pre: listFiles(_deps.sessionsDir(), { match: n => n.endsWith('.jsonl'), maxDepth: 0, since }),
    claude_code: listFiles(_deps.claudeDir(), { match: n => n.endsWith('.jsonl'), maxDepth: 1, since }),
    codex: listFiles(_deps.codexDir(), { match: n => n.endsWith('.jsonl'), maxDepth: 5, since }),
  };
}

function sessionIdOf(filePath) {
  const name = path.basename(filePath).replace(/\.jsonl$/, '');
  return process.platform === 'win32' ? name.replace(/--/g, ':') : name;
}

function safeAliases() {
  try { return _deps.aliases() || {}; } catch { return {}; }
}

async function readPreRecord(f) {
  const lines = await readLines(f.path, {});
  return caseLib.fromPreSession(lines, { session: sessionIdOf(f.path), at: new Date(f.mtime).toISOString(), aliases: safeAliases() });
}

// ── Building the test set ────────────────────────────────────────────────────

const state = {
  run: null,          // the run in progress, or the last one
  building: null,     // promise while a build is under way
  stale: false,       // settings changed since the last build
  broadcast: null,
  timer: null,
  controller: null,
};

function emit(event) {
  if (typeof state.broadcast !== 'function') return;
  try { state.broadcast({ type: 'checkride', ...event }); } catch { /* a closed socket is not our problem */ }
}

function loadSet() {
  return readJson('cases.json', null);
}

function loadFlags() {
  const f = readJson('flags.json', {});
  return { flags: Array.isArray(f.flags) ? f.flags : [], dismissed: Array.isArray(f.dismissed) ? f.dismissed : [] };
}

/**
 * Read the history that is turned on and write the test set.
 * @returns {Promise<Object>} What was found
 */
function build({ signal } = {}) {
  if (state.building) return state.building;
  state.building = _build(signal).finally(() => { state.building = null; });
  return state.building;
}

async function _build(signal) {
  const config = getConfig();
  const files = sourceFiles(config);
  emit({ phase: 'building' });

  const steps = [];
  const squawks = [];
  const read = { pre: 0, claude_code: 0, codex: 0 };
  const preRecords = new Map();
  const add = (record) => {
    const cut = caseLib.buildCases(record);
    steps.push(...cut.steps);
    squawks.push(...cut.squawks);
  };

  if (config.sources.pre) {
    for (const f of files.pre.slice(0, MAX_FILES_PER_SOURCE * 5)) {
      if (signal && signal.aborted) break;
      const record = await readPreRecord(f);
      preRecords.set(record.session, record);
      add(record);
      read.pre++;
    }
  }
  if (config.sources.claude_code) {
    for (const f of files.claude_code.slice(0, MAX_FILES_PER_SOURCE)) {
      if (signal && signal.aborted) break;
      const lines = await readLines(f.path, {
        quick: (l) => l.includes('"type":"user"') || l.includes('"type":"assistant"'),
        pick: slimClaudeEntry,
        signal,
      });
      add(caseLib.fromClaudeCode(lines, { session: path.basename(f.path, '.jsonl'), at: new Date(f.mtime).toISOString() }));
      read.claude_code++;
    }
  }
  if (config.sources.codex) {
    for (const f of files.codex.slice(0, MAX_FILES_PER_SOURCE)) {
      if (signal && signal.aborted) break;
      const lines = await readLines(f.path, { pick: slimCodexEntry, signal });
      add(caseLib.fromCodex(lines, { session: path.basename(f.path, '.jsonl'), at: new Date(f.mtime).toISOString() }));
      read.codex++;
    }
  }

  // Squawks flagged by hand in the chat.
  const { flags } = loadFlags();
  const flagged = await resolveFlags(flags, preRecords);
  const byId = new Map();
  const place = (s) => `${s.source}|${s.session}|${s.round}`;
  const flaggedPlaces = new Set(flagged.filter(s => s.round !== undefined).map(place));
  // One squawk per reply: the owner's flag stands in for the correction found there.
  for (const s of squawks) if (!flaggedPlaces.has(place(s))) byId.set(s.id, s);
  for (const s of flagged) byId.set(s.id, s);

  const kept = caseLib.selectCases(steps, { limit: config.max_cases });
  const set = {
    built: new Date(_deps.now()).toISOString(),
    read,
    found: { steps: steps.length, squawks: byId.size },
    steps: kept,
    squawks: [...byId.values()].sort((a, b) => String(b.at || '').localeCompare(String(a.at || ''))),
  };
  writeJson('cases.json', set);
  state.stale = false;
  emit({ phase: 'built', cases: kept.length, squawks: set.squawks.length });
  return summarizeSet(set);
}

async function resolveFlags(flags, preRecords = new Map()) {
  const out = [];
  for (const flag of flags) {
    let record = preRecords.get(flag.session);
    if (!record) {
      const name = process.platform === 'win32' ? String(flag.session).replace(/:/g, '--') : String(flag.session);
      const p = path.join(_deps.sessionsDir(), name + '.jsonl');
      if (fs.existsSync(p)) {
        let mtime = _deps.now();
        try { mtime = fs.statSync(p).mtimeMs; } catch { /* keep now */ }
        record = await readPreRecord({ path: p, mtime });
        preRecords.set(flag.session, record);
      }
    }
    const squawk = record ? caseLib.squawkFromFlag(record, flag) : null;
    if (squawk) out.push(squawk);
    else {
      // Nothing to test yet, but the note is still worth keeping in the list.
      out.push({
        id: flag.id, type: 'squawk', origin: 'flagged', source: 'pre', session: flag.session, at: flag.at || null,
        kind: 'general', task: '', note: String(flag.note || '').slice(0, 300), messages: [], avoid: [], expect: [], testable: false,
      });
    }
  }
  return out;
}

function summarizeSet(set) {
  const byKind = {};
  for (const c of (set && set.steps) || []) byKind[c.kind] = (byKind[c.kind] || 0) + 1;
  const bySource = {};
  for (const c of (set && set.steps) || []) bySource[c.source] = (bySource[c.source] || 0) + 1;
  return {
    built: set ? set.built : null,
    total: set ? set.steps.length : 0,
    squawks: set ? set.squawks.length : 0,
    byKind,
    bySource,
    read: (set && set.read) || {},
    found: (set && set.found) || {},
  };
}

// ── Squawks ──────────────────────────────────────────────────────────────────

/**
 * Record a correction the owner flagged on a reply.
 * @param {{ session: string, match?: string, note?: string }} input
 */
async function flagSquawk({ session, match, request, note, step } = {}) {
  if (!session || typeof session !== 'string') throw new CheckrideError('session is required');
  const store = loadFlags();
  const flag = {
    id: 's_f' + Math.abs(hashCode(session + '|' + (match || '') + '|' + _deps.now())).toString(36),
    session,
    match: String(match || '').slice(0, 400),
    request: String(request || '').slice(0, 400),
    note: String(note || '').slice(0, 600),
    step: !!step,
    at: new Date(_deps.now()).toISOString(),
  };
  store.flags.push(flag);
  writeJson('flags.json', store);

  // Show it straight away, without waiting for the next full build.
  const [squawk] = await resolveFlags([flag]);
  const set = loadSet() || { built: null, read: {}, found: {}, steps: [], squawks: [] };
  const same = (s) => squawk.round !== undefined && s.source === squawk.source && s.session === squawk.session && s.round === squawk.round;
  set.squawks = [squawk, ...set.squawks.filter(s => s.id !== squawk.id && !same(s))];
  writeJson('cases.json', set);
  emit({ phase: 'squawk', id: squawk.id });
  return squawkView(squawk, resultsFor(currentModel().key));
}

function hashCode(s) {
  let h = 0;
  for (let i = 0; i < s.length; i++) h = ((h << 5) - h + s.charCodeAt(i)) | 0;
  return h;
}

function dismissSquawk(id) {
  const store = loadFlags();
  if (!store.dismissed.includes(id)) store.dismissed.push(id);
  store.flags = store.flags.filter(f => f.id !== id);
  writeJson('flags.json', store);
  const set = loadSet();
  if (set) {
    set.squawks = set.squawks.filter(s => s.id !== id);
    writeJson('cases.json', set);
  }
  return true;
}

function squawkView(s, results) {
  const r = (results && results.cases && results.cases[s.id]) || null;
  let status = 'untested';
  if (!s.testable) status = 'untestable';
  else if (r) status = r.pass ? 'cleared' : 'open';
  return {
    id: s.id,
    origin: s.origin || 'detected',
    source: s.source,
    kind: s.kind,
    label: KIND_LABEL[s.kind] || s.kind,
    at: s.at,
    task: s.task,
    note: s.note,
    wrong: s.avoid && s.avoid.length ? scoring.describeCall(s.avoid[0]) : '',
    right: s.expect && s.expect.length ? scoring.describeCall(s.expect[0]) : '',
    testable: !!s.testable,
    mustNotRepeat: !!s.mustNotRepeat,
    status,
    passes: r ? r.passes : 0,
    attempts: r ? r.attempts : 0,
    did: r ? r.did : '',
    verdict: r ? r.verdict : '',
    tested: r ? r.at : null,
  };
}

function listSquawks(modelKey) {
  const set = loadSet();
  if (!set) return [];
  const { dismissed } = loadFlags();
  const results = resultsFor(modelKey || currentModel().key);
  return set.squawks.filter(s => !dismissed.includes(s.id)).map(s => squawkView(s, results));
}

// ── Results and ratings ──────────────────────────────────────────────────────

function loadResults() {
  const r = readJson('results.json', {});
  return r && typeof r === 'object' ? r : {};
}

function resultsFor(modelKey) {
  return loadResults()[modelKey] || null;
}

function levelOf(score, n) {
  if (!n || n < MIN_CASES) return 'unrated';
  if (score >= RATED) return 'rated';
  if (score >= LOW) return 'marginal';
  return 'low';
}

/**
 * Ratings for one model from the latest result of every case still in the set.
 * @returns {{ overall: number|null, n: number, kinds: Object<string, {score, n, passed, level}> }}
 */
function ratingsFrom(results, set) {
  const out = { overall: null, n: 0, kinds: {} };
  if (!results || !results.cases) return out;
  const live = new Map(((set && set.steps) || []).map(c => [c.id, c]));
  const cutoff = _deps.now() - RESULT_MAX_AGE_MS;
  const sums = {};
  let total = 0;
  let count = 0;
  for (const [id, r] of Object.entries(results.cases)) {
    if (r.type !== 'step' || !live.has(id)) continue;
    if (r.at && Date.parse(r.at) < cutoff) continue;
    const kind = live.get(id).kind;
    if (!sums[kind]) sums[kind] = { sum: 0, n: 0, passed: 0 };
    sums[kind].sum += r.score;
    sums[kind].n++;
    if (r.pass) sums[kind].passed++;
    total += r.score;
    count++;
  }
  for (const [kind, s] of Object.entries(sums)) {
    const score = Math.round((s.sum / s.n) * 100);
    out.kinds[kind] = { score, n: s.n, passed: s.passed, level: levelOf(score, s.n) };
  }
  if (count) out.overall = Math.round((total / count) * 100);
  out.n = count;
  return out;
}

let _ratingCache = { key: '', at: 0, value: null };
function currentRatings() {
  const key = currentModel().key;
  const now = _deps.now();
  if (_ratingCache.key === key && now - _ratingCache.at < 15000 && _ratingCache.value) return _ratingCache.value;
  const value = ratingsFrom(resultsFor(key), loadSet());
  _ratingCache = { key, at: now, value };
  return value;
}
function dropRatingCache() { _ratingCache = { key: '', at: 0, value: null }; }

/**
 * The rating of the model in use for one kind of work.
 * @returns {{ kind, label, score: number|null, n: number, level: 'rated'|'marginal'|'low'|'unrated' }}
 */
function ratingFor(kind) {
  const r = currentRatings().kinds[kind];
  return {
    kind,
    label: KIND_LABEL[kind] || kind,
    score: r ? r.score : null,
    n: r ? r.n : 0,
    level: r ? r.level : 'unrated',
  };
}

/**
 * Should PRE ask before this tool call? Only when the owner turned that on, the
 * tool changes things, and the model is not rated for this kind of work.
 * @returns {null | { reason: string, summary: string, rating: Object }}
 */
function askFirst(toolName, args) {
  let config;
  try { config = getConfig(); } catch { return null; }
  if (!config.ask_first.enabled || !ASK_TOOLS.has(toolName)) return null;
  const call = { tool: toolName, args: args || {} };
  const rating = ratingFor(scoring.kindOf(call));
  if (rating.level !== 'unrated' && rating.score >= config.ask_first.below) return null;
  const reason = rating.level === 'unrated'
    ? `this model has no checkride rating for ${rating.label.toLowerCase()} work yet`
    : `this model is rated ${rating.score} of 100 for ${rating.label.toLowerCase()} work`;
  return { reason, summary: scoring.describeCall(call), rating };
}

/**
 * Should a message about this kind of work go to the frontier tier instead?
 * Only when the owner turned hand-off on and the model is measured low.
 * @returns {null | { kind, label, score, note }}
 */
function handOff(kind) {
  let config;
  try { config = getConfig(); } catch { return null; }
  if (!config.hand_off.enabled) return null;
  const rating = ratingFor(kind);
  if (rating.level === 'unrated' || rating.score >= config.hand_off.below) return null;
  return { kind, label: rating.label, score: rating.score, note: `checkride rates ${rating.label.toLowerCase()} work ${rating.score} of 100` };
}

// ── One attempt ──────────────────────────────────────────────────────────────

function domainsFor(c) {
  const tiers = require('./tool-tiers');
  const active = new Set();
  const text = c.messages.filter(m => m.role === 'user').map(m => m.content).join('\n').toLowerCase();
  for (const [keyword, domains] of Object.entries(tiers.KEYWORD_MAP)) {
    if (text.includes(keyword)) for (const d of domains) active.add(d);
  }
  const names = new Set();
  for (const call of [...(c.expect || []), ...(c.avoid || [])]) names.add(call.tool);
  for (const m of c.messages) for (const tc of m.tool_calls || []) names.add(tc.function && tc.function.name);
  for (const [domain, tools] of Object.entries(tiers.DOMAINS)) {
    if (tools.some(t => names.has(t))) active.add(domain);
  }
  return active;
}

/**
 * Make the recorded conversation fit the model's window: earlier requests go
 * first, then long tool results are shortened.
 * @returns {Array|null} null when the current request alone does not fit
 */
function fitMessages(messages, budgetTokens) {
  let list = messages.map(m => ({ ...m }));
  const size = () => _deps.estimateTokens(list);
  if (size() <= budgetTokens) return list;
  // Everything before the request being worked on is background.
  let lastUser = -1;
  for (let i = 0; i < list.length; i++) if (list[i].role === 'user') lastUser = i;
  while (lastUser > 0 && size() > budgetTokens) { list.shift(); lastUser--; }
  for (let pass = 0; pass < 6 && size() > budgetTokens; pass++) {
    let longest = -1;
    for (let i = 0; i < list.length; i++) {
      if (list[i].role !== 'tool') continue;
      if (longest === -1 || String(list[i].content).length > String(list[longest].content).length) longest = i;
    }
    if (longest === -1 || String(list[longest].content).length < 400) break;
    const text = String(list[longest].content);
    list[longest].content = text.slice(0, Math.floor(text.length / 2)) + '\n…[cut]';
  }
  return size() <= budgetTokens ? list : null;
}

function callsOf(result) {
  let list = result && result.toolCalls;
  if ((!list || !list.length) && result && result.response) {
    try { list = _deps.parseTextToolCalls(result.response) || []; } catch { list = []; }
  }
  const aliases = safeAliases();
  return (list || []).map(tc => {
    const raw = String((tc.function && tc.function.name) || tc.name || '').trim();
    if (!raw) return null;
    return { tool: aliases[raw] || raw, args: scoring.parseArgs(tc.function ? tc.function.arguments : tc.arguments) };
  }).filter(Boolean);
}

/**
 * Ask the model for its next step at the moment a case describes.
 * @returns {Promise<{ calls: Array, text: string } | { skipped: string }>}
 */
async function attempt(c, target, signal) {
  const cwd = c.cwd && fs.existsSync(c.cwd) ? c.cwd : os.homedir();
  const system = _deps.buildSystemPrompt(cwd);
  const tools = (_deps.buildToolDefs({ activeDomains: domainsFor(c) }) || [])
    .filter(t => !INTERNAL_TOOLS.has(t.function && t.function.name));

  const fixed = _deps.estimateTokens([{ role: 'system', content: system }]) + Math.ceil(JSON.stringify(tools).length / 3.6);
  const answer = Math.min(ANSWER_TOKENS, Math.max(512, Math.floor(target.ctx / 4)));
  const budget = target.ctx - fixed - answer - 512;
  if (budget < 200) {
    return { skipped: `PRE's own instructions and tool list (about ${fixed.toLocaleString('en-US')} tokens) leave no room in this model's ${target.ctx.toLocaleString('en-US')}-token window` };
  }
  const fitted = fitMessages(c.messages, budget);
  if (!fitted) return { skipped: 'the recorded conversation does not fit this model\'s window' };

  const remoteStyle = ['openai', 'azure', 'anthropic', 'gemini'].includes(target.type);
  const controller = new AbortController();
  const onAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener('abort', onAbort, { once: true });
  }
  const timer = setTimeout(() => controller.abort(), _timeouts.attempt);
  try {
    const result = await callModel(target, {
      messages: [{ role: 'system', content: system }, ...fitted],
      tools,
      maxTokens: answer,
      signal: controller.signal,
      onToken: () => {},
      extraOptions: { temperature: 0.4 },
      ...(remoteStyle ? { think: false } : {}),
    });
    const calls = callsOf(result);
    if (calls.length === 0 && result && result.truncated) {
      return { skipped: 'the model ran out of answer room before choosing a step' };
    }
    return { calls, text: String((result && result.response) || '').slice(0, 400) };
  } finally {
    clearTimeout(timer);
    if (signal) signal.removeEventListener('abort', onAbort);
  }
}

// ── A run ────────────────────────────────────────────────────────────────────

function status() {
  const r = state.run;
  if (!r) return { active: false, building: !!state.building };
  return {
    active: !!r.active, building: !!state.building,
    id: r.id, mode: r.mode, model: r.model, done: r.done, total: r.total,
    phase: r.phase, message: r.message || '', started: r.started, finished: r.finished || null, kind: r.kind || null,
  };
}

/**
 * Start a run. Returns at once; progress is broadcast and kept in status().
 * @param {{ mode?: 'quick'|'full'|'squawks', model?: string, nightly?: boolean }} opts
 */
async function start({ mode = 'quick', model = null, nightly = false } = {}) {
  if (state.run && state.run.active) throw new CheckrideError('A checkride is already running.', 409);
  if (!['quick', 'full', 'squawks'].includes(mode)) throw new CheckrideError('mode must be quick, full or squawks');
  // Taken before the first await, so a second start cannot slip in beside this one.
  const run = {
    id: 'r_' + _deps.now().toString(36),
    active: true, mode, nightly: !!nightly,
    model: null, done: 0, total: 0, phase: 'starting', started: new Date(_deps.now()).toISOString(),
  };
  state.run = run;
  const controller = new AbortController();
  state.controller = controller;

  let target;
  let plan;
  let config;
  try {
    config = getConfig();
    target = await resolveTarget(model);
    if (!target.local && !config.allow_remote) {
      throw new CheckrideError('This model is not on this machine or network, and a checkride sends parts of past sessions to the model it tests. Allow that in the Checkride settings first.', 403);
    }
    let set = loadSet();
    if (!set || state.stale) { await build({ signal: controller.signal }); set = loadSet(); }
    else if (loadFlags().flags.length) {
      // A flagged reply may have been redone since; pick the redo up.
      const fresh = await resolveFlags(loadFlags().flags);
      const ids = new Set(fresh.map(s => s.id));
      set.squawks = [...fresh, ...set.squawks.filter(s => !ids.has(s.id))];
      writeJson('cases.json', set);
    }
    plan = planRun(set, mode, config);
    if (plan.items.length === 0) {
      throw new CheckrideError(mode === 'squawks'
        ? 'There is no squawk that can be tested yet.'
        : 'There are no test cases yet. Use PRE for a few tasks, or turn on another source of history in the Checkride settings.', 400);
    }
  } catch (err) {
    run.active = false;
    run.phase = 'failed';
    run.message = err.message;
    run.finished = new Date(_deps.now()).toISOString();
    throw err;
  }

  run.model = { key: target.key, label: target.label, local: target.local };
  run.total = plan.items.length * plan.repeats;
  run.phase = 'running';
  emit({ phase: 'running', runId: run.id, done: 0, total: run.total, model: run.model, mode });

  run.promise = execute(run, plan, target, controller.signal).catch((err) => {
    run.phase = 'failed';
    run.message = err.message;
  }).finally(() => {
    run.active = false;
    run.finished = new Date(_deps.now()).toISOString();
    if (state.controller === controller) state.controller = null;
    const sum = run.summary || {};
    emit({
      phase: run.phase, runId: run.id, done: run.done, total: run.total, model: run.model, mode, message: run.message || '',
      overall: mode === 'squawks' || sum.overall === undefined ? null : sum.overall,
      previous: sum.previous === undefined ? null : sum.previous,
      cleared: (sum.cleared || []).length, open: (sum.open || []).length,
    });
  });
  return { runId: run.id, total: run.total, model: run.model };
}

function stop() {
  if (!state.run || !state.run.active) return false;
  state.run.stopping = true;
  if (state.controller) state.controller.abort();
  return true;
}

function planRun(set, mode, config) {
  const { dismissed } = loadFlags();
  const squawks = set.squawks.filter(s => s.testable && !dismissed.includes(s.id));
  if (mode === 'squawks') return { items: squawks, repeats: Math.max(2, config.repeats) };
  const n = mode === 'quick' ? config.quick_sample : config.full_sample;
  // The set is already balanced and newest first, so its head is the sample:
  // the same cases every time, which is what makes two runs comparable.
  const steps = set.steps.slice(0, n);
  // Tools change least between neighbours when cases are grouped by kind,
  // which lets the model server reuse its cache of the prompt.
  steps.sort((a, b) => a.kind.localeCompare(b.kind));
  return { items: [...steps, ...squawks], repeats: mode === 'quick' ? 1 : config.repeats };
}

async function execute(run, plan, target, signal) {
  const slots = _deps.slots();
  const outcomes = new Map(); // case id → { case, attempts: [...] }
  let errorsInRow = 0;
  let errors = 0;
  let skipped = 0;
  let lastSkip = '';

  outer:
  for (const c of plan.items) {
    const entry = { c, attempts: [] };
    outcomes.set(c.id, entry);
    for (let i = 0; i < plan.repeats; i++) {
      if (signal.aborted) break outer;
      run.kind = c.kind;
      // The owner's own turn comes first.
      await slots.waitForIdle();
      if (signal.aborted) break outer;
      let handle = null;
      try {
        handle = await slots.acquireSlot('background', signal);
        const got = await attempt(c, target, signal);
        if (got.skipped) {
          skipped++;
          lastSkip = got.skipped;
          entry.skipped = got.skipped;
          run.done += plan.repeats - i;
          emit({ phase: 'running', runId: run.id, done: run.done, total: run.total, kind: c.kind, mode: run.mode, model: run.model });
          break; // the same case will not fit the second time either
        }
        entry.attempts.push(got);
        errorsInRow = 0;
      } catch (err) {
        if (signal.aborted) break outer;
        errors++;
        errorsInRow++;
        entry.error = err.message;
        if (errorsInRow >= 3) {
          run.message = `Stopped after three requests in a row failed: ${err.message}`;
          run.phase = 'failed';
          break outer;
        }
      } finally {
        if (handle) handle.release();
      }
      run.done++;
      emit({ phase: 'running', runId: run.id, done: run.done, total: run.total, kind: c.kind, mode: run.mode, model: run.model });
    }
  }

  const cancelled = signal.aborted || run.stopping;
  const summary = record(run, plan, target, outcomes, { errors, skipped, lastSkip, cancelled });
  if (run.phase !== 'failed') {
    if (cancelled) { run.phase = 'cancelled'; run.message = 'Stopped. What was finished has been kept.'; }
    else if (summary.scored === 0) {
      run.phase = 'failed';
      run.message = lastSkip ? `No case could be run: ${lastSkip}.` : 'No case produced a result.';
    } else run.phase = 'complete';
  }
  run.summary = summary;
  return summary;
}

/**
 * How much the same cases moved between two runs, in points, and whether that
 * is more than run-to-run noise (the model does not answer the same way twice):
 * the mean difference must be over twice its standard error.
 * @param {Array<{ before: number, after: number }>} pairs
 * @returns {{ change: number|null, changeClear: boolean }}
 */
function changeOf(pairs) {
  if (!pairs || pairs.length < MIN_CASES) return { change: null, changeClear: false };
  const n = pairs.length;
  const diffs = pairs.map(p => p.after - p.before);
  const mean = diffs.reduce((a, b) => a + b, 0) / n;
  const variance = diffs.reduce((a, d) => a + (d - mean) ** 2, 0) / (n - 1);
  const standardError = Math.sqrt(variance / n);
  const change = Math.round(mean * 100);
  return { change, changeClear: Math.abs(change) >= 3 && Math.abs(mean) > 2 * standardError };
}

/** Score what came back, save it, and write the logbook entry. */
function record(run, plan, target, outcomes, { errors, skipped, lastSkip, cancelled }) {
  const all = loadResults();
  const prior = all[target.key] || { label: target.label, local: target.local, cases: {}, history: [] };
  const before = ratingsFrom(prior, loadSet());
  const cases = { ...prior.cases };
  const at = new Date(_deps.now()).toISOString();
  const cleared = [];
  const stillOpen = [];
  let scored = 0;
  const again = { all: [], kinds: {} };

  for (const { c, attempts } of outcomes.values()) {
    if (attempts.length === 0) continue;
    if (c.type === 'squawk') {
      const judged = attempts.map(a => scoring.judgeSquawk(c, a.calls));
      const passes = judged.filter(j => j.pass).length;
      const need = Math.max(1, Math.ceil(attempts.length * 2 / 3));
      const pass = passes >= need;
      const lastTry = attempts[attempts.length - 1];
      const wasCleared = !!(cases[c.id] && cases[c.id].pass);
      cases[c.id] = {
        type: 'squawk', at, pass, passes, attempts: attempts.length,
        verdict: judged[judged.length - 1].verdict,
        did: lastTry.calls.length ? scoring.describeCall(lastTry.calls[0]) : 'answered in words',
      };
      const brief = { id: c.id, note: c.note, task: c.task, passes, attempts: attempts.length };
      if (pass && !wasCleared) cleared.push(brief);
      if (!pass) stillOpen.push(brief);
      continue;
    }
    const scores = attempts.map(a => scoring.scoreStep(c.expect, a.calls));
    const mean = scores.reduce((s, x) => s + x.score, 0) / scores.length;
    const lastTry = attempts[attempts.length - 1];
    // The same case, flown before: what a change is measured on.
    const flownBefore = prior.cases[c.id];
    if (flownBefore && flownBefore.type === 'step') {
      const pair = { before: flownBefore.score, after: mean };
      again.all.push(pair);
      (again.kinds[c.kind] = again.kinds[c.kind] || []).push(pair);
    }
    cases[c.id] = {
      type: 'step', at, kind: c.kind,
      score: Math.round(mean * 100) / 100,
      pass: mean >= PASS,
      attempts: attempts.length,
      did: lastTry.calls.length ? scoring.describeCall(lastTry.calls[0]) : 'answered in words',
    };
    scored++;
  }

  const next = { label: target.label, local: target.local, cases, history: prior.history || [] };
  const after = ratingsFrom(next, loadSet());
  if (scored > 0 && after.overall !== null) {
    next.history = [...next.history, { at, overall: after.overall, n: after.n, mode: run.mode }].slice(-60);
  }
  all[target.key] = next;
  writeJson('results.json', all);
  dropRatingCache();

  // A change is only said for cases that were flown both times: a rating over
  // 8 cases and one over 60 are not the same measurement.
  const kinds = KINDS.map(k => k.key).filter(k => after.kinds[k]).map(k => ({
    kind: k, label: KIND_LABEL[k],
    score: after.kinds[k].score, n: after.kinds[k].n, level: after.kinds[k].level,
    previous: before.kinds[k] ? before.kinds[k].score : null,
    ...changeOf(again.kinds[k]),
  }));
  const overallChange = changeOf(again.all);
  const summary = {
    id: run.id, at, mode: run.mode, nightly: !!run.nightly,
    model: { key: target.key, label: target.label },
    overall: after.overall, previous: before.overall, n: after.n,
    change: overallChange.change, changeClear: overallChange.changeClear, changeOn: again.all.length,
    scored, errors, skipped, skipNote: lastSkip || '', cancelled: !!cancelled,
    kinds, cleared, open: stillOpen,
    seen: false,
  };
  if (scored > 0 || cleared.length || stillOpen.length) {
    const book = readJson('logbook.json', { entries: [] });
    book.entries = [summary, ...(book.entries || [])].slice(0, 30);
    if (run.nightly) book.lastNightly = at.slice(0, 10);
    writeJson('logbook.json', book);
  }
  return summary;
}

// ── What the panel shows ─────────────────────────────────────────────────────

function logbook() {
  const book = readJson('logbook.json', { entries: [] });
  return { entries: book.entries || [], lastNightly: book.lastNightly || null };
}

function markLogbookSeen() {
  const book = readJson('logbook.json', { entries: [] });
  for (const e of book.entries || []) e.seen = true;
  writeJson('logbook.json', book);
  return true;
}

/** Other tested models next to the one in use, on the cases both have taken. */
function compareModels(all, set, currentKey) {
  const live = new Set(((set && set.steps) || []).map(c => c.id));
  const kindOfCase = new Map(((set && set.steps) || []).map(c => [c.id, c.kind]));
  const mine = (all[currentKey] && all[currentKey].cases) || {};
  const out = [];
  for (const [key, r] of Object.entries(all)) {
    const ratings = ratingsFrom(r, set);
    const row = { key, label: r.label || key, local: r.local !== false, current: key === currentKey, overall: ratings.overall, n: ratings.n, history: (r.history || []).slice(-12) };
    if (key !== currentKey) {
      const perKind = {};
      let n = 0; let a = 0; let b = 0;
      for (const [id, theirs] of Object.entries(r.cases || {})) {
        if (theirs.type !== 'step' || !live.has(id) || !mine[id] || mine[id].type !== 'step') continue;
        n++; a += mine[id].score; b += theirs.score;
        const k = kindOfCase.get(id);
        if (!perKind[k]) perKind[k] = { mine: 0, theirs: 0, n: 0 };
        perKind[k].mine += mine[id].score; perKind[k].theirs += theirs.score; perKind[k].n++;
      }
      const kindsWon = Object.values(perKind).filter(k => k.theirs > k.mine + 1e-9).length;
      row.shared = n ? { n, mine: Math.round(a / n * 100), theirs: Math.round(b / n * 100), kindsWon, kindsTotal: Object.keys(perKind).length } : null;
    }
    out.push(row);
  }
  return out.sort((x, y) => (y.current ? 1 : 0) - (x.current ? 1 : 0) || (y.overall || 0) - (x.overall || 0));
}

function frontierTierOn() {
  try { return !!require('./router').getConfig().frontier_enabled; } catch { return false; }
}

function overview() {
  const config = getConfig();
  const set = loadSet();
  const cur = currentModel();
  const all = loadResults();
  const ratings = ratingsFrom(all[cur.key], set);
  const files = sourceFiles(config);
  const countOf = (kind) => ((set && set.steps) || []).filter(c => c.kind === kind).length;
  return {
    config,
    model: cur,
    status: status(),
    stale: !!state.stale,
    cases: summarizeSet(set),
    sources: {
      pre: { found: files.pre.length, on: config.sources.pre },
      claude_code: { found: files.claude_code.length, on: config.sources.claude_code },
      codex: { found: files.codex.length, on: config.sources.codex },
    },
    ratings: {
      overall: ratings.overall,
      n: ratings.n,
      history: ((all[cur.key] && all[cur.key].history) || []).slice(-20),
      kinds: KINDS.map(k => ({
        kind: k.key, label: k.label, cases: countOf(k.key),
        score: ratings.kinds[k.key] ? ratings.kinds[k.key].score : null,
        n: ratings.kinds[k.key] ? ratings.kinds[k.key].n : 0,
        passed: ratings.kinds[k.key] ? ratings.kinds[k.key].passed : 0,
        level: ratings.kinds[k.key] ? ratings.kinds[k.key].level : 'unrated',
      })).filter(k => k.cases > 0 || k.n > 0),
    },
    thresholds: { rated: RATED, low: LOW, minCases: MIN_CASES },
    // Hand-off needs somewhere to hand off to: the router's frontier tier.
    frontier: frontierTierOn(),
    squawks: listSquawks(cur.key),
    models: compareModels(all, set, cur.key),
    logbook: logbook().entries.slice(0, 5),
  };
}

/** The few facts the sidebar strip and the welcome card show. */
function summary() {
  const set = loadSet();
  const cur = currentModel();
  const ratings = currentRatings();
  const squawks = listSquawks(cur.key);
  return {
    model: cur,
    status: status(),
    overall: ratings.overall,
    n: ratings.n,
    level: ratings.overall === null ? 'unrated' : levelOf(ratings.overall, ratings.n),
    cases: set ? set.steps.length : 0,
    squawks: {
      total: squawks.length,
      open: squawks.filter(s => s.status === 'open').length,
      untested: squawks.filter(s => s.status === 'untested').length,
    },
    unseen: logbook().entries.find(e => !e.seen) || null,
  };
}

/** The cases of one kind of work with the model's latest result on each. */
function kindDetails(kind, modelKey) {
  const set = loadSet();
  const results = resultsFor(modelKey || currentModel().key);
  return ((set && set.steps) || []).filter(c => c.kind === kind).map(c => {
    const r = (results && results.cases && results.cases[c.id]) || null;
    return {
      id: c.id, source: c.source, at: c.at, task: c.task,
      steps: c.messages.filter(m => m.role === 'assistant' && m.tool_calls).length,
      expected: c.expect.map(scoring.describeCall),
      did: r ? r.did : null, score: r ? Math.round(r.score * 100) : null, pass: r ? r.pass : null, tested: r ? r.at : null,
    };
  });
}

// ── Nightly run ──────────────────────────────────────────────────────────────

function tick() {
  let config;
  try { config = getConfig(); } catch { return; }
  if (!config.nightly.enabled) return;
  if (state.run && state.run.active) return;
  const now = new Date(_deps.now());
  if (now.getHours() !== config.nightly.hour) return;
  const today = now.toISOString().slice(0, 10);
  if (logbook().lastNightly === today || state.nightlyTried === today) return;
  let busy = false;
  try { busy = _deps.slots().isUserActive(); } catch { busy = false; }
  if (busy) return; // try again at the next tick
  state.nightlyTried = today;
  start({ mode: 'full', nightly: true }).catch((err) => {
    console.log(`[checkride] nightly run not started: ${err.message}`);
  });
}

function init({ broadcast } = {}) {
  if (broadcast) state.broadcast = broadcast;
  if (!state.timer) {
    state.timer = setInterval(tick, 5 * 60 * 1000);
    if (state.timer.unref) state.timer.unref();
  }
}

function shutdown() {
  if (state.timer) { clearInterval(state.timer); state.timer = null; }
  stop();
}

module.exports = {
  DEFAULTS, RATED, LOW, MIN_CASES, CheckrideError,
  getConfig, setConfig,
  build, start, stop, status,
  overview, summary, kindDetails, logbook, markLogbookSeen,
  flagSquawk, dismissSquawk, listSquawks,
  ratingFor, askFirst, handOff, currentModel, candidates,
  init, shutdown,
  // for tests
  _deps, _timeouts,
  _setDir(d) { _dir = d; _configCache = null; dropRatingCache(); },
  _reset() {
    state.run = null; state.building = null; state.stale = false; state.controller = null; state.nightlyTried = null;
    _configCache = null; dropRatingCache();
  },
  _state: state,
  _tick: tick,
  describeProvider, fitMessages, ratingsFrom, planRun, changeOf, slimClaudeEntry, slimCodexEntry,
};
