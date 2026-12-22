#!/usr/bin/env node
// PRE — choose a model server other than the built-in Ollama / llama.cpp setup.
//
// The installers (install.sh, install-linux.sh, install.ps1) run this when the
// user picks "LM Studio" or "An API endpoint" for the model. One implementation
// for all three systems: it asks for the endpoint, lists the models it offers,
// checks that a request works, looks up the model's context window, and saves
// the result to ~/.pre/connections.json. It needs Node.js and nothing else
// (no npm install), so it can run early in an install.
//
//   node setup-provider.js                       ask everything
//   node setup-provider.js --kind lmstudio       LM Studio on this machine
//   node setup-provider.js --kind endpoint       an OpenAI-compatible, Azure or Anthropic endpoint
//   node setup-provider.js --type openai --base-url URL --model NAME [--api-version V] [--context N] --yes
//                                                no questions (the API key comes from PRE_PROVIDER_API_KEY)
//   node setup-provider.js --show                print the provider in use and its context window
//   node setup-provider.js --current             one JSON line describing the provider in use (asks nobody)
//   node setup-provider.js --use ollama          go back to the built-in Ollama model (saved endpoints are kept)
//   node setup-provider.js --kind llamacpp --model TAG [--port N] [--context N]
//                                                use the llama.cpp server PRE runs itself
//
// Exit codes: 0 saved, 1 could not be completed, 2 bad arguments, 3 cancelled.

const fs = require('fs');
const path = require('path');
const http = require('http');
const https = require('https');
const readline = require('readline');

const STYLES = {
  openai: {
    label: 'OpenAI-compatible',
    blurb: 'OpenAI, OpenRouter, Groq, Together, vLLM, LM Studio, or a llama.cpp / Ollama server',
    example: 'https://api.openai.com/v1',
    hint: 'The address that ends where "/chat/completions" begins - usually it ends in /v1.',
    modelPrompt: 'Model name',
  },
  azure: {
    label: 'Azure OpenAI / Azure AI Foundry',
    blurb: 'a model deployed in your Azure resource',
    example: 'https://my-resource.openai.azure.com/openai',
    hint: 'The resource address ending in /openai, or the full "Target URI" Azure shows for the deployment.',
    modelPrompt: 'Deployment name',
  },
  anthropic: {
    label: 'Anthropic (Claude)',
    blurb: 'the Claude API, or Claude deployed through Azure AI Foundry',
    example: 'https://api.anthropic.com',
    hint: 'The API address. PRE adds /v1/messages when it is missing.',
    modelPrompt: 'Model name',
  },
};

const LMSTUDIO_URL = 'http://localhost:1234/v1';
const DEFAULT_AZURE_VERSION = '2024-10-21';
const CANCEL = Symbol('cancel');

// ── pure helpers (exported for tests) ──────────────────────────────────────

function parseArgs(argv) {
  const out = { _: [] };
  const flags = new Set(['yes', 'show', 'help', 'no-test', 'json', 'current']);
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) { out._.push(a); continue; }
    const eq = a.indexOf('=');
    const name = (eq > 0 ? a.slice(2, eq) : a.slice(2)).toLowerCase();
    if (flags.has(name)) { out[name] = true; continue; }
    if (eq > 0) { out[name] = a.slice(eq + 1); continue; }
    const next = argv[i + 1];
    if (next === undefined || next.startsWith('--')) { out[name] = ''; continue; }
    out[name] = next;
    i++;
  }
  return out;
}

/** Tidy what a person pastes: quotes, spaces, a missing scheme. Returns '' when it is not a URL. */
function cleanUrl(input) {
  let s = String(input || '').trim().replace(/^["'<]+|["'>]+$/g, '').trim();
  if (!s) return '';
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(s)) {
    // "localhost:1234/v1" or "api.example.com/v1": local addresses get http, the rest https
    const host = s.split('/')[0].split(':')[0].toLowerCase();
    const local = host === 'localhost' || /^(127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(host) || !host.includes('.');
    s = (local ? 'http://' : 'https://') + s;
  }
  try {
    const u = new URL(s);
    if (u.protocol !== 'http:' && u.protocol !== 'https:') return '';
    if (!u.hostname) return '';
  } catch { return ''; }
  return s.replace(/\/+$/, '');
}

/**
 * The base URL to save for a style, from what the person entered. People paste
 * the full request URL as often as the base; both must work.
 */
function normalizeBaseUrl(type, input) {
  let url = cleanUrl(input);
  if (!url) return '';
  if (type === 'openai') {
    url = url.replace(/\/(chat\/completions|completions|responses|models|embeddings)$/i, '');
  }
  if (type === 'anthropic') {
    const { normalizeAnthropicUrl } = require('./src/connections');
    url = normalizeAnthropicUrl(url);
  }
  return url; // azure: connections.js rebuilds the deployment URL from the model name
}

/** Guess the style from an address, for the non-interactive path and as the menu default. */
function guessType(url) {
  const u = String(url || '').toLowerCase();
  if (/anthropic/.test(u) || /\/v1\/messages$/.test(u)) return 'anthropic';
  if (/\.openai\.azure\.com|\.cognitiveservices\.azure\.com|\/openai\/deployments\//.test(u)) return 'azure';
  return 'openai';
}

function request(url, { method = 'GET', headers = {}, body = null, timeoutMs = 8000 } = {}) {
  return new Promise((resolve) => {
    let u;
    try { u = new URL(url); } catch { return resolve({ ok: false, status: 0, error: 'not a valid address' }); }
    const lib = u.protocol === 'https:' ? https : http;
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
      const chunks = [];
      let size = 0;
      res.on('data', (c) => { size += c.length; if (size <= 8 * 1024 * 1024) chunks.push(c); });
      res.on('end', () => {
        const text = Buffer.concat(chunks).toString('utf-8');
        let json = null;
        try { json = JSON.parse(text); } catch { /* not JSON */ }
        resolve({ ok: res.statusCode >= 200 && res.statusCode < 300, status: res.statusCode, json, text });
      });
      res.on('error', (err) => resolve({ ok: false, status: 0, error: err.message }));
    });
    req.on('error', (err) => resolve({ ok: false, status: 0, error: explainNetworkError(err) }));
    req.setTimeout(timeoutMs, () => { req.destroy(new Error('timed out')); });
    if (payload) req.write(payload);
    req.end();
  });
}

function explainNetworkError(err) {
  const code = err && err.code;
  if (code === 'ECONNREFUSED') return 'nothing is listening at that address (connection refused)';
  if (code === 'ENOTFOUND' || code === 'EAI_AGAIN') return 'that host name could not be found';
  if (code === 'CERT_HAS_EXPIRED' || /certificate/i.test(String(err && err.message))) return `certificate problem: ${err.message}`;
  if (/timed out/i.test(String(err && err.message))) return 'no answer (timed out)';
  return String((err && err.message) || err);
}

function authHeaders(type, apiKey, apiVersion) {
  if (type === 'anthropic') return { 'anthropic-version': apiVersion || '2023-06-01', ...(apiKey ? { 'x-api-key': apiKey } : {}) };
  if (type === 'azure') return apiKey ? { 'api-key': apiKey } : {};
  return apiKey ? { Authorization: `Bearer ${apiKey}` } : {};
}

/** Model ids out of whichever list shape the service returns. */
function modelIds(json) {
  const list = Array.isArray(json) ? json : (json && (json.data || json.models)) || [];
  if (!Array.isArray(list)) return [];
  const ids = list.map(m => (typeof m === 'string' ? m : m && (m.id || m.name || m.key || m.model)))
    .filter(v => typeof v === 'string' && v)
    .map(v => v.replace(/^models\//, ''));
  return [...new Set(ids)];
}

/**
 * The models an endpoint offers. { ok, models, error, status }.
 * Azure has no list a deployment key can read, so it reports ok with none.
 */
async function listModels({ type, base_url: baseUrl, api_key: apiKey, api_version: apiVersion }) {
  if (type === 'azure') return { ok: true, models: [], note: 'Azure does not list deployments to an API key' };
  const root = type === 'anthropic' ? baseUrl.replace(/\/messages$/, '') : baseUrl;
  const res = await request(`${root}/models${type === 'anthropic' ? '?limit=100' : ''}`, { headers: authHeaders(type, apiKey, apiVersion) });
  if (res.ok && res.json) return { ok: true, models: modelIds(res.json), status: res.status };
  let error = res.error || `HTTP ${res.status}`;
  if (res.status === 401 || res.status === 403) error = `the API key was not accepted (HTTP ${res.status})`;
  else if (res.status === 404) error = 'no model list at that address (HTTP 404)';
  else if (res.status && res.text && res.text.trimStart().startsWith('<')) error = `that address returned a web page, not an API (HTTP ${res.status})`;
  const detail = res.json && res.json.error && (res.json.error.message || res.json.error);
  if (detail && typeof detail === 'string' && !error.includes(detail)) error += `: ${detail}`;
  return { ok: false, models: [], error, status: res.status };
}

/** LM Studio's own listing: which models are loaded, and with what context. */
async function lmStudioModels(baseUrl) {
  let origin = '';
  try { origin = new URL(baseUrl).origin; } catch { return []; }
  const res = await request(`${origin}/api/v0/models`, { timeoutMs: 4000 });
  const list = res.ok && res.json && Array.isArray(res.json.data) ? res.json.data : [];
  return list.filter(m => m && m.id && m.type !== 'embeddings').map(m => ({
    id: m.id,
    loaded: m.state === 'loaded',
    context: m.state === 'loaded' ? m.loaded_context_length : 0,
    max: m.max_context_length || 0,
  }));
}

function fmtTokens(n) {
  return Number(n).toLocaleString('en-US');
}

// ── saving ─────────────────────────────────────────────────────────────────

/**
 * Write the provider to ~/.pre/connections.json through the same code the
 * settings page uses. A connections file that exists but cannot be read is set
 * aside first: it holds the user's other credentials, and overwriting it with
 * an empty one would lose them.
 */
function saveProvider(config) {
  const { CONNECTIONS_FILE } = require('./src/constants');
  const connections = require('./src/connections');
  fs.mkdirSync(path.dirname(CONNECTIONS_FILE), { recursive: true });
  let backup = '';
  if (fs.existsSync(CONNECTIONS_FILE)) {
    const raw = fs.readFileSync(CONNECTIONS_FILE, 'utf-8');
    if (raw.trim()) {
      try { JSON.parse(raw.replace(/^\uFEFF/, '')); } catch {
        backup = `${CONNECTIONS_FILE}.unreadable-${Date.now()}`;
        fs.copyFileSync(CONNECTIONS_FILE, backup);
      }
    }
  }
  connections.setProvider(config);
  try { fs.chmodSync(CONNECTIONS_FILE, 0o600); } catch { /* Windows */ }
  return { file: CONNECTIONS_FILE, backup };
}

/** The provider PRE would use right now, described without asking any server. */
function currentProvider() {
  let p = { type: 'ollama' };
  try { p = require('./src/connections').getProvider() || p; } catch { /* unreadable settings: Ollama */ }
  const names = { ollama: 'Ollama', llamacpp: 'llama.cpp', tinygrad: 'tinygrad', gemini: 'Google Gemini' };
  let label = names[p.type] || (STYLES[p.type] || {}).label || p.type;
  if (p.type === 'openai' && /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\]):1234(\/|$)/i.test(p.base_url || '')) label = 'LM Studio';
  return {
    provider: p.type,
    label,
    base_url: p.base_url || '',
    model: p.model || p.model_path || '',
    // true when PRE itself installs and runs the model (Ollama or llama.cpp)
    builtin: p.type === 'ollama' || p.type === 'llamacpp',
  };
}

/**
 * Make the llama.cpp server PRE runs itself the provider. Settings a user made
 * earlier (draft model, GPU layers, a model that still exists) are kept.
 */
function saveLlamaCpp({ model, port, context }) {
  const connections = require('./src/connections');
  const { resolveModelPath } = require('./src/llamacpp-model');
  let prev = {};
  try { prev = (connections.getAllProviders() || {}).llamacpp || {}; } catch { /* none */ }
  const keepModel = prev.model_path && resolveModelPath(prev.model_path) ? prev.model_path : '';
  const usePort = parseInt(port, 10) || parseInt(prev.port, 10) || 8080;
  return saveProvider({
    type: 'llamacpp',
    base_url: `http://127.0.0.1:${usePort}`,
    port: usePort,
    model_path: keepModel || model,
    draft_model_path: prev.draft_model_path || '',
    grammar_enabled: prev.grammar_enabled !== false,
    flash_attn: prev.flash_attn !== false,
    n_gpu_layers: prev.n_gpu_layers ?? -1,
    context_size: parseInt(context, 10) || parseInt(prev.context_size, 10) || 131072,
    parallel: parseInt(prev.parallel, 10) || 1,
  });
}

async function describeContext() {
  const cw = require('./src/context-window');
  await cw.refresh({ force: true, timeoutMs: 6000 }).catch(() => {});
  return cw.info();
}

// ── terminal ───────────────────────────────────────────────────────────────

function makeTerminal(input = process.stdin, output = process.stdout) {
  const tty = !!input.isTTY;
  const color = !!output.isTTY && !process.env.NO_COLOR;
  const paint = (code, s) => (color ? `\x1b[${code}m${s}\x1b[0m` : s);
  const rl = readline.createInterface({ input, output, terminal: tty });
  let closed = false;
  let muted = '';   // while an API key is typed: the prompt to keep visible
  rl.on('close', () => { closed = true; });
  // Hide what is typed for an API key (only possible on a real terminal).
  // readline redraws "prompt + text" on some keys, so keep the prompt and mask the rest.
  const write = rl._writeToOutput;
  rl._writeToOutput = function (s) {
    if (!muted || !tty) return write.call(rl, s);
    if (s.startsWith(muted)) return write.call(rl, muted + '*'.repeat(s.length - muted.length));
    return write.call(rl, s.replace(/[^\r\n]/g, '*'));
  };
  // With piped input every line arrives at once; queue them so each question gets its own
  const lines = [];
  const waiting = [];
  if (!tty) {
    rl.on('line', (l) => { const w = waiting.shift(); if (w) w(l); else lines.push(l); });
    rl.on('close', () => { while (waiting.length) waiting.shift()(CANCEL); });
  }
  const ask = (question, { secret = false } = {}) => new Promise((resolve) => {
    if (!tty) {
      output.write(question);
      if (lines.length) { output.write('\n'); return resolve(lines.shift()); }
      if (closed) { output.write('\n'); return resolve(CANCEL); }
      waiting.push((v) => { output.write('\n'); resolve(v); });
      return;
    }
    if (closed) return resolve(CANCEL);
    const onClose = () => resolve(CANCEL);
    rl.once('close', onClose);
    rl.question(question, (answer) => {
      rl.removeListener('close', onClose);
      muted = '';
      resolve(answer);
    });
    if (secret) muted = question;
  });
  return {
    ask,
    say: (s = '') => output.write(s + '\n'),
    ok: (s) => output.write(paint('32', `  ${s}`) + '\n'),
    warn: (s) => output.write(paint('33', `  ${s}`) + '\n'),
    dim: (s) => output.write(paint('2', `  ${s}`) + '\n'),
    head: (s) => output.write('\n' + paint('1', `  ${s}`) + '\n\n'),
    close: () => rl.close(),
  };
}

function isBack(answer) {
  return answer === CANCEL || /^(b|back|q|quit|cancel)$/i.test(String(answer).trim());
}

/** Pick from a numbered list, or type a value. Returns CANCEL to go back. */
async function choose(t, title, items, { allowOther = true, defaultIndex = 0 } = {}) {
  const shown = items.slice(0, 40);
  t.say(`  ${title}`);
  shown.forEach((it, i) => t.say(`    ${String(i + 1).padStart(2)}) ${it.label}`));
  if (items.length > shown.length) t.dim(`  ... and ${items.length - shown.length} more (type a name to use one of them)`);
  for (;;) {
    const answer = await t.ask(`  Choice [${defaultIndex + 1}${allowOther ? ', or type a name' : ''}, b = back]: `);
    if (isBack(answer)) return CANCEL;
    const s = String(answer).trim();
    if (!s) return items[defaultIndex].value;
    if (/^\d+$/.test(s)) {
      const n = parseInt(s, 10);
      if (n >= 1 && n <= shown.length) return shown[n - 1].value;
      t.warn(`Pick a number from 1 to ${shown.length}.`);
      continue;
    }
    const exact = items.find(it => it.value === s);
    if (exact) return exact.value;
    if (allowOther) return s;
    t.warn('Pick one of the numbers.');
  }
}

// ── the conversation ───────────────────────────────────────────────────────

async function askLmStudio(t, preset) {
  let baseUrl = normalizeBaseUrl('openai', preset.base_url || LMSTUDIO_URL);
  for (;;) {
    const listed = await listModels({ type: 'openai', base_url: baseUrl, api_key: '' });
    if (!listed.ok) {
      t.warn(`LM Studio is not answering at ${baseUrl}: ${listed.error}.`);
      t.say('  In LM Studio open the Developer tab and switch "Status" to Running, then press Enter.');
      const answer = await t.ask('  Enter = try again, or type another address, b = back: ');
      if (isBack(answer)) return CANCEL;
      const typed = String(answer).trim();
      if (typed) {
        const next = normalizeBaseUrl('openai', /\/v\d+$/.test(typed.replace(/\/+$/, '')) ? typed : `${typed.replace(/\/+$/, '')}/v1`);
        if (next) baseUrl = next; else t.warn('That does not look like an address.');
      }
      continue;
    }
    const details = await lmStudioModels(baseUrl);
    const byId = new Map(details.map(d => [d.id, d]));
    const ids = (details.length ? details.map(d => d.id) : listed.models).filter(id => !/embed/i.test(id));
    if (!ids.length) {
      t.warn('LM Studio is running but has no chat model downloaded yet.');
      const answer = await t.ask('  Download a model in LM Studio, then press Enter to look again (b = back): ');
      if (isBack(answer)) return CANCEL;
      continue;
    }
    // Loaded models first, the roomiest at the top: they answer at once, and
    // a model loaded with a small window cannot hold PRE's instructions and tools.
    const rank = (id) => { const d = byId.get(id); return d && d.loaded ? 1 + (d.context || 0) : 0; };
    ids.sort((a, b) => rank(b) - rank(a));
    t.ok(`LM Studio is running at ${baseUrl} (${ids.length} model${ids.length === 1 ? '' : 's'}).`);
    t.say('');
    const items = ids.map((id) => {
      const d = byId.get(id);
      const note = !d ? '' : d.loaded ? `  (loaded, ${fmtTokens(d.context)}-token context)` : '  (not loaded - LM Studio loads it on first use)';
      return { value: id, label: id + note };
    });
    const model = preset.model || await choose(t, 'Which model should PRE use?', items);
    if (model === CANCEL) return CANCEL;
    const config = { type: 'openai', base_url: baseUrl, model, api_key: '' };
    // Not part of what is saved: whether a test request would have to wait for a model load
    Object.defineProperty(config, 'loaded', { value: !!(byId.get(model) || {}).loaded, enumerable: false });
    Object.defineProperty(config, 'label', { value: 'LM Studio', enumerable: false });
    return config;
  }
}

async function askEndpoint(t, preset) {
  let type = preset.type;
  if (!type) {
    const picked = await choose(t, 'What kind of endpoint is it?', Object.entries(STYLES).map(([value, s]) => ({
      value, label: `${s.label} - ${s.blurb}`,
    })), { allowOther: false });
    if (picked === CANCEL) return CANCEL;
    type = picked;
  }
  const style = STYLES[type];

  let baseUrl = '';
  for (;;) {
    t.say('');
    t.dim(style.hint);
    const answer = preset.base_url || await t.ask(`  Endpoint address [e.g. ${style.example}]: `);
    if (isBack(answer)) return CANCEL;
    baseUrl = normalizeBaseUrl(type, answer);
    if (baseUrl) {
      if (baseUrl !== String(answer).trim().replace(/\/+$/, '')) t.dim(`Using ${baseUrl}`);
      break;
    }
    preset.base_url = '';
    t.warn('That does not look like an address. It should start with http:// or https://.');
  }

  let apiKey = preset.api_key;
  if (apiKey === undefined) {
    const answer = await t.ask('  API key (typing is hidden; Enter for none): ', { secret: true });
    if (answer === CANCEL) return CANCEL;
    apiKey = String(answer).trim();
  }

  let apiVersion = preset.api_version;
  if (type === 'azure' && !apiVersion) {
    const answer = await t.ask(`  API version [${DEFAULT_AZURE_VERSION}]: `);
    if (isBack(answer)) return CANCEL;
    apiVersion = String(answer).trim() || DEFAULT_AZURE_VERSION;
  }

  let model = preset.model;
  if (!model) {
    const listed = await listModels({ type, base_url: baseUrl, api_key: apiKey, api_version: apiVersion });
    if (!listed.ok) t.warn(`Could not list the models: ${listed.error}.`);
    const ids = listed.models.filter(id => !/embed|whisper|tts|moderation|dall-e|image/i.test(id));
    if (ids.length) {
      t.ok(`The endpoint answered (${ids.length} model${ids.length === 1 ? '' : 's'}).`);
      t.say('');
      const picked = await choose(t, 'Which model should PRE use?', ids.map(id => ({ value: id, label: id })));
      if (picked === CANCEL) return CANCEL;
      model = picked;
    } else {
      for (;;) {
        const answer = await t.ask(`  ${style.modelPrompt}: `);
        if (isBack(answer)) return CANCEL;
        model = String(answer).trim();
        if (model) break;
        t.warn(`A ${style.modelPrompt.toLowerCase()} is needed.`);
      }
    }
  }

  const config = { type, base_url: baseUrl, model, api_key: apiKey || '' };
  if (type === 'azure') config.api_version = apiVersion || DEFAULT_AZURE_VERSION;
  if (preset.context) config.context_window = preset.context;
  return config;
}

/** Ask one small request of the endpoint. { success, message } */
async function testConfig(config) {
  const { testProvider } = require('./src/connections');
  try { return await testProvider(config); } catch (err) { return { success: false, message: err.message }; }
}

async function interactive(t, preset) {
  for (;;) {
    let kind = preset.kind;
    if (!kind) {
      const picked = await choose(t, 'Where is the model?', [
        { value: 'lmstudio', label: 'LM Studio on this machine' },
        { value: 'endpoint', label: 'An API endpoint - OpenAI-compatible, Azure, or Anthropic' },
      ], { allowOther: false });
      if (picked === CANCEL) return CANCEL;
      kind = picked;
    }
    const config = kind === 'lmstudio' ? await askLmStudio(t, preset) : await askEndpoint(t, preset);
    if (config === CANCEL) {
      if (preset.kind) return CANCEL;
      continue;
    }

    if (kind === 'lmstudio' && !config.loaded) {
      // A test request would make LM Studio load the model first, which can take minutes
      t.say('');
      t.dim('LM Studio loads this model on the first request, so no test request was sent.');
    } else if (!preset['no-test']) {
      t.say('');
      t.say('  Sending a test request...');
      const result = await testConfig(config);
      if (result.success) {
        t.ok(`It works: ${result.model || config.model} answered.`);
        if (result.base_url && result.base_url !== config.base_url) {
          t.dim(`Using ${result.base_url} (the address needed "/v1").`);
          config.base_url = result.base_url;
        }
      } else {
        t.warn(`The test request failed: ${result.message || 'no details'}`);
        const answer = await t.ask('  r = enter it again, s = save it anyway, b = back [r]: ');
        if (isBack(answer)) return CANCEL;
        if (!/^s/i.test(String(answer).trim())) {
          // start the questions over, keeping nothing that was typed
          for (const k of ['base_url', 'model', 'api_key', 'api_version', 'type']) if (!preset._fixed.has(k)) delete preset[k];
          continue;
        }
      }
    }
    return config;
  }
}

// PRE's own instructions and tool definitions take about this much of the window
const PRE_OVERHEAD_TOKENS = 11000;

/** "32768", "128k", "1m", "200,000" -> tokens, or 0 when it is not a usable size. */
function parseTokens(input) {
  const s = String(input || '').trim().toLowerCase().replace(/[,_\s]/g, '');
  const m = s.match(/^(\d+(?:\.\d+)?)(k|m)?$/);
  if (!m) return 0;
  const tokens = Math.round(parseFloat(m[1]) * (m[2] === 'm' ? 1000000 : m[2] === 'k' ? 1000 : 1));
  return tokens >= 1024 && tokens <= 16 * 1024 * 1024 ? tokens : 0;
}

async function finish(t, config, { askContext }) {
  const saved = saveProvider(config);
  if (saved.backup) t.warn(`The old connections file could not be read; a copy was kept at ${saved.backup}`);
  let ctx = await describeContext();
  const cw = require('./src/context-window');

  // Nobody could say how big the window is: ask, because guessing wrong either
  // overruns a small model or compacts a large one far too early.
  if (askContext && ctx.source === 'default') {
    t.say('');
    t.warn('The endpoint does not report this model\'s context window.');
    for (;;) {
      const answer = await t.ask(`  Context window in tokens, if you know it (Enter = ${fmtTokens(ctx.tokens)}): `);
      if (answer === CANCEL || !String(answer).trim()) break;
      const tokens = parseTokens(answer);
      if (tokens) {
        config.context_window = tokens;
        saveProvider(config);
        ctx = await describeContext();
        break;
      }
      t.warn('Enter a number of tokens, such as 32768, 128k or 1m.');
    }
  }

  const style = STYLES[config.type] || { label: config.type };
  t.say('');
  t.ok(`Saved to ${saved.file}`);
  t.say(`    Provider:        ${config.label || style.label}`);
  t.say(`    Endpoint:        ${config.base_url}`);
  t.say(`    Model:           ${config.model}`);
  t.say(`    Context window:  ${cw.describe(ctx)}`);
  if (ctx.source === 'default' && !askContext) {
    t.dim('PRE reads the real size from the model server once the model is loaded.');
  }
  if (ctx.source === 'server' && ctx.tokens < PRE_OVERHEAD_TOKENS + 5000) {
    t.say('');
    t.warn(`That window is small for PRE: its instructions and tools alone take about ${fmtTokens(PRE_OVERHEAD_TOKENS)} tokens.`);
    t.warn('Load the model with a larger context (32,000 tokens or more works well), or pick another model.');
  }
  return ctx;
}

function usage() {
  return [
    'Usage: node setup-provider.js [--kind lmstudio|endpoint] [--type openai|azure|anthropic]',
    '                              [--base-url URL] [--model NAME] [--api-version V] [--context TOKENS]',
    '                              [--yes] [--no-test] [--show]',
    '       node setup-provider.js --current                 (one JSON line: the provider in use)',
    '       node setup-provider.js --use ollama              (back to the built-in Ollama model)',
    '       node setup-provider.js --kind llamacpp --model TAG [--port N] [--context N]',
    '',
    'With --yes nothing is asked; the API key is read from PRE_PROVIDER_API_KEY.',
    'Exit codes: 0 saved, 1 could not be completed, 2 bad arguments, 3 cancelled.',
  ].join('\n');
}

async function main(argv = process.argv.slice(2), io = {}) {
  const args = parseArgs(argv);
  const t = makeTerminal(io.input, io.output);
  try {
    if (args.help) { t.say(usage()); return 0; }

    if (args.show) {
      const p = require('./src/connections').getProvider();
      const ctx = await describeContext();
      const cw = require('./src/context-window');
      if (args.json) t.say(JSON.stringify({ provider: p.type, base_url: p.base_url || '', model: p.model || '', context: ctx.tokens, source: ctx.source }));
      else {
        t.say(`  Provider:        ${(STYLES[p.type] || {}).label || p.type}`);
        if (p.base_url) t.say(`  Endpoint:        ${p.base_url}`);
        if (p.model) t.say(`  Model:           ${p.model}`);
        t.say(`  Context window:  ${cw.describe(ctx)}`);
      }
      return 0;
    }

    if (args.current) {
      t.say(JSON.stringify(currentProvider()));
      return 0;
    }

    if (args.use !== undefined) {
      if (args.use !== 'ollama') { t.warn('--use takes one value: ollama.'); return 2; }
      const before = currentProvider();
      if (before.provider !== 'ollama') {
        require('./src/connections').removeProvider();
        t.ok(`PRE now uses its Ollama model (the ${before.label} settings are kept).`);
      }
      return 0;
    }

    if (args.kind === 'llamacpp') {
      if (!args.model) { t.warn('--model is required with --kind llamacpp (an Ollama tag or a .gguf path).'); return 2; }
      const saved = saveLlamaCpp({ model: args.model, port: args.port, context: args.context });
      if (saved.backup) t.warn(`The old connections file could not be read; a copy was kept at ${saved.backup}`);
      t.ok(`Provider set to llama.cpp (${saved.file})`);
      return 0;
    }

    const preset = {};
    if (args.kind) {
      if (!['lmstudio', 'endpoint'].includes(args.kind)) { t.warn(`Unknown --kind "${args.kind}".`); t.say(usage()); return 2; }
      preset.kind = args.kind;
    }
    if (args.type) {
      if (!STYLES[args.type]) { t.warn(`Unknown --type "${args.type}". Use openai, azure or anthropic.`); return 2; }
      preset.type = args.type;
      preset.kind = preset.kind || 'endpoint';
    }
    if (args['base-url']) preset.base_url = args['base-url'];
    if (args.model) preset.model = args.model;
    if (args['api-version']) preset.api_version = args['api-version'];
    if (args.context) {
      const n = parseInt(String(args.context).replace(/[,_]/g, ''), 10);
      if (!(n >= 1024)) { t.warn('--context must be a number of tokens (1024 or more).'); return 2; }
      preset.context = n;
    }
    if (args['no-test']) preset['no-test'] = true;
    const envKey = process.env.PRE_PROVIDER_API_KEY;
    if (envKey !== undefined && envKey !== '') preset.api_key = envKey;
    preset._fixed = new Set(Object.keys(preset));

    if (args.yes) {
      // No questions: everything must have been given
      if (!preset.kind) preset.kind = 'endpoint';
      if (preset.kind === 'lmstudio') {
        preset.base_url = preset.base_url || LMSTUDIO_URL;
        preset.type = 'openai';
      }
      if (!preset.base_url) { t.warn('--base-url is required with --yes.'); return 2; }
      preset.type = preset.type || guessType(preset.base_url);
      const baseUrl = normalizeBaseUrl(preset.type, preset.base_url);
      if (!baseUrl) { t.warn(`"${preset.base_url}" is not a usable address.`); return 2; }
      const config = { type: preset.type, base_url: baseUrl, api_key: preset.api_key || '' };
      if (preset.type === 'azure') config.api_version = preset.api_version || DEFAULT_AZURE_VERSION;
      if (preset.context) config.context_window = preset.context;
      config.model = preset.model || '';
      if (!config.model) {
        const listed = await listModels(config);
        const ids = listed.models.filter(id => !/embed|whisper|tts|moderation|dall-e|image/i.test(id));
        if (preset.kind === 'lmstudio') {
          // Of the models LM Studio has loaded, the one with the most room to work in
          const loaded = (await lmStudioModels(baseUrl)).filter(m => m.loaded)
            .sort((a, b) => (b.context || 0) - (a.context || 0)).map(m => m.id);
          config.model = loaded[0] || ids[0] || '';
        } else if (ids.length === 1) {
          config.model = ids[0];
        }
        if (!config.model) {
          t.warn(listed.ok ? '--model is required: the endpoint offers more than one model (or none).' : `--model is required (the model list could not be read: ${listed.error}).`);
          return 2;
        }
      }
      if (!preset['no-test']) {
        const result = await testConfig(config);
        if (result.success) {
          t.ok(`Test request answered by ${result.model || config.model}.`);
          if (result.base_url) config.base_url = result.base_url;
        } else {
          t.warn(`The test request failed: ${result.message || 'no details'}`);
          t.warn('Saving the settings anyway; correct them later in Settings > Model.');
        }
      }
      await finish(t, config, { askContext: false });
      return 0;
    }

    const config = await interactive(t, preset);
    if (config === CANCEL) { t.say('  Nothing was changed.'); return 3; }
    await finish(t, config, { askContext: config.label !== 'LM Studio' });
    return 0;
  } catch (err) {
    t.warn(`Could not finish: ${err && err.message ? err.message : err}`);
    return 1;
  } finally {
    t.close();
  }
}

module.exports = { main, parseArgs, cleanUrl, normalizeBaseUrl, guessType, modelIds, parseTokens, listModels, lmStudioModels, saveProvider, saveLlamaCpp, currentProvider, STYLES };

if (require.main === module) {
  main().then((code) => { process.exitCode = code; });
}
