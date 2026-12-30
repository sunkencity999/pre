// PRE Web GUI — the context window of the model actually in use.
//
// ~/.pre/context is the window PRE asks Ollama for, so with Ollama it is the
// answer. With any other provider the window belongs to that server or
// service, and assuming ~/.pre/context there is wrong in both directions: a
// model loaded with 8K gets overrun, a 1M-token model is shown as 13% full
// when it is at 2%. So the window is looked up where it is defined:
//
//   llama.cpp        GET <origin>/props              default_generation_settings.n_ctx
//   LM Studio        GET <origin>/api/v0/models      loaded_context_length
//   Ollama (/v1)     GET <origin>/api/ps             context_length
//   OpenAI-style     GET <base>/models[/<id>]        context_length, context_window, max_model_len, ...
//   Anthropic        GET <base>/models/<id>          max_input_tokens
//   Gemini           GET <base>/models/<id>          inputTokenLimit
//
// and when the server does not say: "context_window" in the provider's
// settings, the value last seen for that model, a short table of well-known
// model families, and finally ~/.pre/context.
//
// current() is synchronous and never waits: it returns the best value known
// now and starts a lookup in the background when the answer is missing or old.
// refresh() waits for the lookup (with a deadline), for the places that can.

const fs = require('fs');
const path = require('path');
const http = require('http');
const https = require('https');
const { MODEL_CTX, PRE_DIR } = require('./constants');

const MIN_TOKENS = 1024;
const MAX_TOKENS = 16 * 1024 * 1024;
const LOCAL_MAX_AGE_MS = 15 * 1000;        // a local server can reload a model with another size at any time
const REMOTE_MAX_AGE_MS = 30 * 60 * 1000;  // a hosted model's window does not change under us
const REMOTE_RETRY_MS = 10 * 60 * 1000;    // a hosted service that could not say: ask again later, not constantly
const PROBE_TIMEOUT_MS = 2500;
const MAX_BODY = 8 * 1024 * 1024;          // some services list hundreds of models
const REMEMBERED_MAX = 24;

// Estimates for when the service has no way to ask. First match wins.
const KNOWN_MODELS = [
  [/claude-haiku-4-5/, 200000],
  [/claude-(fable|mythos|opus|sonnet|haiku)-[5-9]/, 1000000],
  [/claude-(opus-4-[6-9]|sonnet-4-[6-9])/, 1000000],
  [/claude-/, 200000],
  [/gpt-4\.1/, 1047576],
  [/gpt-5/, 400000],
  [/(^|[/_-])o[134](-|$)/, 200000],
  [/gpt-4o|gpt-4-turbo|chatgpt-4o/, 128000],
  [/gpt-4-32k/, 32768],
  [/gpt-4/, 8192],
  [/gpt-3\.5/, 16385],
  [/gemini-1\.5-pro/, 2097152],
  [/gemini-/, 1048576],
];

let _providerSource = () => require('./connections').getProvider();
// A broken or unreadable connections file must not take the context bar down with it.
function _provider() {
  try { return _providerSource() || { type: 'ollama' }; } catch { return { type: 'ollama' }; }
}
let _rememberFile = () => path.join(PRE_DIR, 'context-window.json');

const state = { key: '', tokens: 0, source: '', at: 0, pending: null };
const listeners = new Set();

// ── helpers ────────────────────────────────────────────────────────────────

function valid(n) {
  const v = typeof n === 'string' && /^\d+$/.test(n.trim()) ? parseInt(n, 10) : n;
  return Number.isFinite(v) && v >= MIN_TOKENS && v <= MAX_TOKENS ? Math.floor(v) : 0;
}

/** Which model on which server: what a remembered size belongs to. */
function modelKey(p) {
  return [p.type || 'ollama', p.base_url || '', p.model || p.model_path || ''].join('|');
}

/** Everything the answer depends on, so a changed setting is noticed at once. */
function keyOf(p) {
  return [modelKey(p), p.context_window || '', p.context_size || ''].join('|');
}

/**
 * An address on this machine or this network. Includes the names a container
 * uses for the machine it runs on (host.docker.internal, host.containers.internal):
 * PRE in a container next to LM Studio is still talking to a local model.
 */
function isLocalHost(hostname) {
  const h = String(hostname || '').replace(/^\[|\]$/g, '').replace(/\.$/, '').toLowerCase();
  return h === 'localhost' || h === '::1' || h.endsWith('.local') || h.endsWith('.lan')
    || h.endsWith('.internal') || h.endsWith('.localhost') || h.endsWith('.home.arpa')
    || h.endsWith('.ts.net')
    || (/^\d{1,3}(\.\d{1,3}){3}$/.test(h) && /^(127|10|192\.168|172\.(1[6-9]|2\d|3[01])|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\./.test(h))
    || /^(fc|fd)[0-9a-f]{2}:/.test(h) || (!!h && !h.includes('.') && !h.includes(':'));
}

function isLocal(p) {
  if (p.type === 'llamacpp' || p.type === 'tinygrad') return true;
  try { return isLocalHost(new URL(p.base_url).hostname); } catch { return false; }
}

/** GET a JSON document. Resolves null on any failure: a lookup must never throw. */
function getJson(url, headers = {}, { method = 'GET', body = null, timeoutMs = PROBE_TIMEOUT_MS } = {}) {
  return new Promise((resolve) => {
    let u;
    try { u = new URL(url); } catch { return resolve(null); }
    if (u.protocol !== 'http:' && u.protocol !== 'https:') return resolve(null);
    const lib = u.protocol === 'https:' ? https : http;
    let done = false;
    const finish = (v) => { if (!done) { done = true; resolve(v); } };
    const payload = body == null ? null : JSON.stringify(body);
    const req = lib.request({
      hostname: u.hostname.replace(/^\[|\]$/g, ''),
      port: u.port || (u.protocol === 'https:' ? 443 : 80),
      path: u.pathname + u.search,
      method,
      headers: {
        Accept: 'application/json',
        ...(payload ? { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(payload) } : {}),
        ...headers,
      },
    }, (res) => {
      if (res.statusCode < 200 || res.statusCode >= 300) { res.resume(); return finish(null); }
      const chunks = [];
      let size = 0;
      res.on('data', (c) => {
        size += c.length;
        if (size > MAX_BODY) { req.destroy(); return finish(null); }
        chunks.push(c);
      });
      res.on('end', () => {
        try { finish(JSON.parse(Buffer.concat(chunks).toString('utf-8'))); } catch { finish(null); }
      });
      res.on('error', () => finish(null));
    });
    req.on('error', () => finish(null));
    req.setTimeout(timeoutMs, () => { req.destroy(); finish(null); });
    if (payload) req.write(payload);
    req.end();
  });
}

function dig(obj, pathStr) {
  let cur = obj;
  for (const part of pathStr.split('.')) {
    if (cur == null || typeof cur !== 'object') return undefined;
    cur = cur[part];
  }
  return cur;
}

// What a model entry may call its context window, most specific first: the
// size it is loaded with beats the size it could be loaded with.
const CONTEXT_FIELDS = [
  'loaded_context_length', 'context_length', 'context_window', 'max_model_len',
  'max_input_tokens', 'inputTokenLimit', 'input_token_limit', 'n_ctx', 'context_size',
  'top_provider.context_length', 'limits.max_context_window_tokens',
  'capabilities.limits.max_context_window_tokens', 'meta.n_ctx', 'max_context_length',
  'meta.n_ctx_train',
];

/** The context window a model entry reports, or 0. */
function contextOf(entry) {
  if (!entry || typeof entry !== 'object') return 0;
  for (const field of CONTEXT_FIELDS) {
    const v = valid(dig(entry, field));
    if (v) return v;
  }
  return 0;
}

function sameModel(id, wanted) {
  if (!id || !wanted) return false;
  const a = String(id).toLowerCase();
  const b = String(wanted).toLowerCase();
  return a === b || a.replace(/^models\//, '') === b.replace(/^models\//, '') || a.split('/').pop() === b || a === b.split('/').pop();
}

function findModel(list, wanted) {
  if (!Array.isArray(list)) return null;
  const idOf = (m) => m && (m.id || m.name || m.key || m.model);
  return list.find(m => String(idOf(m) || '').toLowerCase() === String(wanted).toLowerCase())
    || list.find(m => sameModel(idOf(m), wanted)) || null;
}

function knownModel(model) {
  const id = String(model || '').toLowerCase();
  if (!id) return 0;
  for (const [pattern, tokens] of KNOWN_MODELS) if (pattern.test(id)) return tokens;
  return 0;
}

// ── remembered values ──────────────────────────────────────────────────────

function readRemembered() {
  try {
    const data = JSON.parse(fs.readFileSync(_rememberFile(), 'utf-8'));
    return data && typeof data === 'object' ? data : {};
  } catch { return {}; }
}

function remembered(key) {
  const entry = readRemembered()[key];
  return entry ? valid(entry.tokens) : 0;
}

function remember(key, tokens) {
  try {
    const data = readRemembered();
    if (data[key] && data[key].tokens === tokens) return;
    data[key] = { tokens, at: new Date().toISOString() };
    const keys = Object.keys(data);
    if (keys.length > REMEMBERED_MAX) {
      keys.sort((a, b) => String(data[a].at).localeCompare(String(data[b].at)));
      for (const k of keys.slice(0, keys.length - REMEMBERED_MAX)) delete data[k];
    }
    fs.mkdirSync(path.dirname(_rememberFile()), { recursive: true });
    fs.writeFileSync(_rememberFile(), JSON.stringify(data, null, 2) + '\n');
  } catch { /* a cache; losing it costs one estimate */ }
}

// ── lookups, one per kind of server ────────────────────────────────────────

function originOf(baseUrl) {
  try { return new URL(baseUrl).origin; } catch { return ''; }
}

async function probeLlamaCpp(origin) {
  const props = await getJson(`${origin}/props`);
  return valid(dig(props, 'default_generation_settings.n_ctx')) || valid(dig(props, 'n_ctx'));
}

/** LM Studio: the size a model is loaded with. `max` is what it could be loaded with. */
async function probeLmStudio(origin, model) {
  const listed = await getJson(`${origin}/api/v0/models`);
  const entry = findModel(listed && listed.data, model);
  if (!entry) {
    const v1 = await getJson(origin + '/api/v1/models');
    const rows = Array.isArray(v1?.models) ? v1.models : [];
    const row = rows.find(m => m?.key === model || (Array.isArray(m?.loaded_instances) && m.loaded_instances.some(i => i?.id === model)));
    const instances = Array.isArray(row?.loaded_instances) ? row.loaded_instances : [];
    const loaded = instances.find(i => i?.id === model) || (instances.length === 1 && instances[0]);
    return { tokens: valid(loaded?.config?.context_length), max: valid(row?.max_context_length) };
  }
  const loaded = entry.state === 'loaded' ? valid(entry.loaded_context_length) : 0;
  return { tokens: loaded, max: valid(entry.max_context_length) };
}

async function probeOllamaLoaded(origin, model) {
  const ps = await getJson(`${origin}/api/ps`);
  const entry = findModel(ps && ps.models, model);
  return entry ? valid(entry.context_length) : 0;
}

async function probeOpenAI(p) {
  const base = String(p.base_url || '').replace(/\/+$/, '');
  if (!base) return null;
  const headers = p.api_key ? { Authorization: `Bearer ${p.api_key}` } : {};
  const origin = originOf(base);
  const local = isLocal(p);

  if (local && origin) {
    const lm = await probeLmStudio(origin, p.model);
    if (lm.tokens) return { tokens: lm.tokens, source: 'server' };
    const viaProps = await probeLlamaCpp(origin);
    if (viaProps) return { tokens: viaProps, source: 'server' };
    const viaPs = await probeOllamaLoaded(origin, p.model);
    if (viaPs) return { tokens: viaPs, source: 'server' };
    // Known to LM Studio but not loaded right now: it will be loaded on the
    // first request, with a size only LM Studio knows. Cap the estimate.
    if (lm.max) return { tokens: 0, cap: lm.max };
  }

  if (p.model) {
    const one = await getJson(`${base}/models/${String(p.model).split('/').map(encodeURIComponent).join('/')}`, headers);
    const direct = contextOf(one) || contextOf(one && one.data);
    if (direct) return { tokens: direct, source: 'server' };
  }
  const list = await getJson(`${base}/models`, headers);
  const entry = findModel((list && (list.data || list.models)) || list, p.model);
  const listed = contextOf(entry);
  return listed ? { tokens: listed, source: 'server' } : null;
}

async function probeAnthropic(p) {
  // base_url is the Messages endpoint (".../v1/messages"); the Models API sits beside it.
  const base = String(p.base_url || '').replace(/\/+$/, '').replace(/\/messages$/, '');
  if (!base || !p.model) return null;
  const info = await getJson(`${base}/models/${encodeURIComponent(p.model)}`, {
    'anthropic-version': p.api_version || '2023-06-01',
    ...(p.api_key ? { 'x-api-key': p.api_key } : {}),
  });
  const tokens = valid(info && info.max_input_tokens);
  return tokens ? { tokens, source: 'server' } : null;
}

async function probeGemini(p) {
  const base = String(p.base_url || '').replace(/\/+$/, '');
  if (!base || !p.model) return null;
  const info = await getJson(`${base}/models/${encodeURIComponent(String(p.model).replace(/^models\//, ''))}`,
    p.api_key ? { 'x-goog-api-key': p.api_key } : {});
  const tokens = valid(info && info.inputTokenLimit);
  return tokens ? { tokens, source: 'server' } : null;
}

async function probe(p) {
  switch (p.type) {
    case 'llamacpp': {
      const tokens = await probeLlamaCpp(originOf(p.base_url) || `http://127.0.0.1:${p.port || 8080}`);
      return tokens ? { tokens, source: 'server' } : null;
    }
    case 'openai': return probeOpenAI(p);
    case 'anthropic': return probeAnthropic(p);
    case 'gemini': return probeGemini(p);
    default: return null; // azure: a deployment name says nothing, and there is no endpoint to ask
  }
}

// ── the answer ─────────────────────────────────────────────────────────────

/** The best value available without asking the server. */
function estimate(p, _key, cap = 0) {
  const configured = valid(p.context_window);
  const fit = (tokens, source) => ({ tokens: cap ? Math.min(tokens, cap) : tokens, source });
  const seen = remembered(modelKey(p));
  if (configured) return seen && seen < configured ? fit(seen, 'remembered') : fit(configured, 'settings');
  if (p.type === 'llamacpp' || p.type === 'tinygrad') {
    const size = valid(p.context_size);
    if (size) return fit(size, 'settings');
  }
  if (seen) return fit(seen, 'remembered');
  const known = knownModel(p.model);
  if (known) return fit(known, 'known-model');
  return fit(MODEL_CTX, 'default');
}

function publish(key, tokens, source) {
  const changed = state.key !== key || state.tokens !== tokens || state.source !== source;
  state.key = key;
  state.tokens = tokens;
  state.source = source;
  state.at = Date.now();
  if (changed) {
    for (const fn of listeners) {
      try { fn(info()); } catch { /* a listener's problem */ }
    }
  }
}

async function lookup(p, key) {
  let found = null;
  try { found = await probe(p); } catch { found = null; }
  if (keyOf(_provider()) !== key) return; // the provider changed while we were asking
  if (found && found.tokens) {
    // The server's word is final, except that a value the user set is a ceiling.
    const configured = valid(p.context_window);
    const tokens = configured ? Math.min(configured, found.tokens) : found.tokens;
    remember(modelKey(p), found.tokens);
    publish(key, tokens, configured && configured < found.tokens ? 'settings' : 'server');
    return;
  }
  const est = estimate(p, key, found && found.cap ? found.cap : 0);
  publish(key, est.tokens, est.source);
}

function start(p, key) {
  if (state.pending && state.pending.key === key) return state.pending.promise;
  const promise = lookup(p, key).finally(() => {
    if (state.pending && state.pending.promise === promise) state.pending = null;
  });
  state.pending = { key, promise };
  return promise;
}

function stale(p, key) {
  if (state.key !== key || !state.tokens) return true;
  const maxAge = isLocal(p) ? LOCAL_MAX_AGE_MS : (state.source === 'server' ? REMOTE_MAX_AGE_MS : REMOTE_RETRY_MS);
  return Date.now() - state.at > maxAge;
}

/** The context window in tokens. Synchronous; may start a background lookup. */
function current() {
  const p = _provider() || { type: 'ollama' };
  if (!p.type || p.type === 'ollama') return MODEL_CTX;
  const key = keyOf(p);
  if (stale(p, key)) start(p, key).catch(() => {});
  if (state.key === key && state.tokens) return state.tokens;
  return estimate(p, key).tokens;
}

/**
 * Look the window up now and wait for the answer, at most `timeoutMs`.
 * With `maxAgeMs`, an answer younger than that is reused.
 */
async function refresh({ force = false, timeoutMs = 3000, maxAgeMs = null } = {}) {
  const p = _provider() || { type: 'ollama' };
  if (!p.type || p.type === 'ollama') return MODEL_CTX;
  const key = keyOf(p);
  const fresh = state.key === key && state.tokens && !force
    && (maxAgeMs == null ? !stale(p, key) : Date.now() - state.at <= maxAgeMs);
  if (!fresh) {
    let timer;
    await Promise.race([
      start(p, key).catch(() => {}),
      new Promise((resolve) => { timer = setTimeout(resolve, timeoutMs); if (timer.unref) timer.unref(); }),
    ]);
    clearTimeout(timer);
  }
  return current();
}

/** What is known about the window: for the status API and the log. */
function info() {
  const p = _provider() || { type: 'ollama' };
  if (!p.type || p.type === 'ollama') return { tokens: MODEL_CTX, source: 'ollama', provider: 'ollama', model: '' };
  const key = keyOf(p);
  const known = state.key === key && state.tokens ? { tokens: state.tokens, source: state.source } : estimate(p, key);
  return { tokens: known.tokens, source: known.source, provider: p.type, model: p.model || '' };
}

const SOURCE_TEXT = {
  ollama: 'set in ~/.pre/context',
  server: 'reported by the model server',
  settings: 'from the provider settings',
  remembered: 'last reported by the model server',
  'known-model': 'typical for this model',
  default: 'not reported by the server; using ~/.pre/context',
};

function describe(i = info()) {
  return `${i.tokens.toLocaleString('en-US')} tokens (${SOURCE_TEXT[i.source] || i.source})`;
}

function onChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

module.exports = {
  current, refresh, info, describe, onChange,
  // for tests and the installer helper
  contextOf, knownModel, estimate, probe, isLocalHost, getJson,
  _setProvider(fn) { _providerSource = fn; },
  _setRememberFile(fn) { _rememberFile = fn; },
  _reset() {
    state.key = ''; state.tokens = 0; state.source = ''; state.at = 0; state.pending = null;
    listeners.clear();
  },
};
