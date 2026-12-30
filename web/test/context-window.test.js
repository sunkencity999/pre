/**
 * The context window PRE reports and sizes itself by: ~/.pre/context with
 * Ollama, and whatever the model's own server says with every other provider.
 * A small fake server plays LM Studio, llama.cpp, an OpenAI-style service,
 * Anthropic and Gemini.
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');

const cw = require('../src/context-window');
const { MODEL_CTX } = require('../src/constants');

let server;
let base;
let routes = {};
let seen = [];
let tmp;
let provider;

beforeAll(async () => {
  server = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://x');
    seen.push({ path: u.pathname, headers: req.headers });
    const route = routes[u.pathname];
    if (route === undefined) {
      res.writeHead(404, { 'Content-Type': 'application/json' });
      return res.end('{"error":"not found"}');
    }
    const body = typeof route === 'function' ? route(req) : route;
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(typeof body === 'string' ? body : JSON.stringify(body));
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  base = `http://127.0.0.1:${server.address().port}`;
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-ctx-'));
});

afterAll(async () => {
  await new Promise(r => server.close(r));
  fs.rmSync(tmp, { recursive: true, force: true });
});

beforeEach(() => {
  routes = {};
  seen = [];
  provider = { type: 'ollama' };
  cw._reset();
  cw._setProvider(() => provider);
  const file = path.join(tmp, `remembered-${Date.now()}-${Math.random()}.json`);
  cw._setRememberFile(() => file);
});

const paths = () => seen.map(s => s.path);

describe('Ollama', () => {
  test('uses ~/.pre/context and asks nobody', async () => {
    expect(cw.current()).toBe(MODEL_CTX);
    expect(await cw.refresh()).toBe(MODEL_CTX);
    expect(cw.info()).toMatchObject({ tokens: MODEL_CTX, source: 'ollama', provider: 'ollama' });
    expect(seen).toHaveLength(0);
  });

  test('a provider setting that cannot be read falls back to Ollama instead of throwing', () => {
    cw._setProvider(() => { throw new Error('connections.json is not JSON'); });
    expect(cw.current()).toBe(MODEL_CTX);
  });
});

describe('LM Studio', () => {
  const lm = (state, loaded) => ({
    data: [
      { id: 'other-model', state: 'loaded', max_context_length: 32768, loaded_context_length: 4096 },
      { id: 'qwen-big', state, max_context_length: 1048576, ...(loaded ? { loaded_context_length: loaded } : {}) },
    ],
  });

  beforeEach(() => {
    provider = { type: 'openai', base_url: `${base}/v1`, model: 'qwen-big', api_key: '' };
    routes['/props'] = { error: 'Unexpected endpoint or method. (GET /props)' }; // LM Studio answers 200 to anything
  });

  test('v1 matches the loaded instance and remembers it only for this model', async () => {
    routes['/api/v1/models'] = {models:[{key:'qwen-big',max_context_length:1048576,
      loaded_instances:[{id:'other',config:{context_length:4096}},{id:'qwen-big',config:{context_length:301251}}]}]};
    expect(await cw.refresh()).toBe(301251);
    routes={};
    expect(await cw.refresh({force:true})).toBe(301251);
    expect(cw.info().source).toBe('remembered');
    provider={...provider,model:'different'};
    expect(cw.info().tokens).toBe(MODEL_CTX);
  });

  test('reports the size the model is loaded with, not the size it could have', async () => {
    routes['/api/v0/models'] = lm('loaded', 166000);
    expect(await cw.refresh()).toBe(166000);
    expect(cw.info()).toMatchObject({ tokens: 166000, source: 'server', provider: 'openai', model: 'qwen-big' });
    expect(cw.describe()).toBe('166,000 tokens (reported by the model server)');
  });

  test('a model that is not loaded yet: the default, never more than the model allows; then the real size once loaded', async () => {
    routes['/api/v0/models'] = { data: [{ id: 'qwen-big', state: 'not-loaded', max_context_length: 8192 }] };
    expect(await cw.refresh()).toBe(Math.min(MODEL_CTX, 8192));
    expect(cw.info().source).toBe('default');

    routes['/api/v0/models'] = lm('loaded', 32000); // the first request loaded it
    expect(await cw.refresh({ force: true })).toBe(32000);

    // Unloaded again (idle timeout): the size it had is the best estimate
    routes['/api/v0/models'] = lm('not-loaded');
    cw._reset();
    cw._setProvider(() => provider);
    expect(await cw.refresh({ force: true })).toBe(32000);
    expect(cw.info().source).toBe('remembered');
  });
});

describe('other local servers', () => {
  test('llama.cpp: n_ctx from /props', async () => {
    provider = { type: 'llamacpp', base_url: base, port: 1, context_size: 131072 };
    routes['/props'] = { default_generation_settings: { n_ctx: 40960 }, total_slots: 2 };
    expect(cw.current()).toBe(131072); // what it was started with, until the server answers
    expect(await cw.refresh()).toBe(40960);
  });

  test('llama.cpp behind the OpenAI-style provider', async () => {
    provider = { type: 'openai', base_url: `${base}/v1`, model: 'gemma', api_key: '' };
    routes['/props'] = { default_generation_settings: { n_ctx: 16384 } };
    expect(await cw.refresh()).toBe(16384);
  });

  test('Ollama behind the OpenAI-style provider: the loaded size from /api/ps', async () => {
    provider = { type: 'openai', base_url: `${base}/v1`, model: 'llama3.3:latest', api_key: '' };
    routes['/api/ps'] = { models: [{ name: 'llama3.3:latest', model: 'llama3.3:latest', context_length: 8192 }] };
    expect(await cw.refresh()).toBe(8192);
  });
});

describe('OpenAI-style services', () => {
  test.each([
    ['context_window on the model (Groq)', { '/v1/models/llama-x': { id: 'llama-x', context_window: 131072 } }, 'llama-x', 131072],
    ['context_length in the list (OpenRouter)', { '/v1/models': { data: [{ id: 'a/b', context_length: 4096 }, { id: 'vendor/model-y', context_length: 200000 }] } }, 'vendor/model-y', 200000],
    ['max_model_len in the list (vLLM)', { '/v1/models': { object: 'list', data: [{ id: 'served', max_model_len: 32768 }] } }, 'served', 32768],
    ['n_ctx_train in the list (llama.cpp)', { '/v1/models': { data: [{ id: 'm.gguf', meta: { n_ctx_train: 65536 } }] } }, 'm.gguf', 65536],
  ])('%s', async (_name, table, model, expected) => {
    Object.assign(routes, table);
    provider = { type: 'openai', base_url: `${base}/v1`, model, api_key: 'sk-test' };
    expect(await cw.refresh()).toBe(expected);
    const authed = seen.filter(s => s.path.startsWith('/v1/'));
    expect(authed.length).toBeGreaterThan(0);
    for (const s of authed) expect(s.headers.authorization).toBe('Bearer sk-test');
  });

  test('a service that does not say: a well-known model family, else ~/.pre/context', async () => {
    routes['/v1/models'] = { data: [{ id: 'gpt-4o', object: 'model', owned_by: 'system' }] };
    provider = { type: 'openai', base_url: `${base}/v1`, model: 'gpt-4o', api_key: 'k' };
    expect(await cw.refresh()).toBe(128000);
    expect(cw.info().source).toBe('known-model');

    provider = { type: 'openai', base_url: `${base}/v1`, model: 'house-blend-7', api_key: 'k' };
    expect(await cw.refresh()).toBe(MODEL_CTX);
    expect(cw.info().source).toBe('default');
    expect(cw.describe()).toMatch(/not reported by the server/);
  });

  test('"context_window" in the settings is used when the service cannot say, and caps what it does say', async () => {
    provider = { type: 'openai', base_url: `${base}/v1`, model: 'house-blend-7', api_key: 'k', context_window: 48000 };
    expect(cw.current()).toBe(48000);
    expect(await cw.refresh()).toBe(48000);
    expect(cw.info().source).toBe('settings');

    routes['/v1/models/house-blend-7'] = { id: 'house-blend-7', context_length: 200000 };
    expect(await cw.refresh({ force: true })).toBe(48000); // the user's ceiling
    provider = { ...provider, context_window: 500000 };
    expect(await cw.refresh({ force: true })).toBe(200000); // but never more than the model has
    expect(cw.info().source).toBe('server');
  });
});

describe('Anthropic', () => {
  test('asks the Models API beside the Messages endpoint, with the API key headers', async () => {
    routes['/v1/models/claude-opus-5-5'] = { type: 'model', id: 'claude-opus-5-5', max_input_tokens: 1000000, max_tokens: 128000 };
    provider = { type: 'anthropic', base_url: `${base}/v1/messages`, model: 'claude-opus-5-5', api_key: 'sk-ant-test', api_version: '2023-06-01' };
    expect(await cw.refresh()).toBe(1000000);
    expect(paths()).toEqual(['/v1/models/claude-opus-5-5']);
    expect(seen[0].headers['x-api-key']).toBe('sk-ant-test');
    expect(seen[0].headers['anthropic-version']).toBe('2023-06-01');
  });

  test('where there is no Models API (Azure AI Foundry), the model family decides', async () => {
    provider = { type: 'anthropic', base_url: `${base}/anthropic/v1/messages`, model: 'claude-haiku-4-5', api_key: 'k' };
    expect(await cw.refresh()).toBe(200000);
    provider = { ...provider, model: 'claude-sonnet-5-5' };
    expect(await cw.refresh()).toBe(1000000);
    expect(cw.info().source).toBe('known-model');
  });
});

describe('Gemini and Azure', () => {
  test('Gemini: inputTokenLimit', async () => {
    routes['/v1beta/models/gemini-x'] = { name: 'models/gemini-x', inputTokenLimit: 1048576, outputTokenLimit: 65536 };
    provider = { type: 'gemini', base_url: `${base}/v1beta`, model: 'gemini-x', api_key: 'g-key' };
    expect(await cw.refresh()).toBe(1048576);
    expect(seen[0].headers['x-goog-api-key']).toBe('g-key');
  });

  test('Azure: nothing to ask, so the deployment name, the setting or the default', async () => {
    const azure = (model, extra = {}) => ({ type: 'azure', base_url: `${base}/openai/deployments/${model}/chat/completions`, model, api_key: 'k', ...extra });
    provider = azure('gpt-4o');
    expect(await cw.refresh()).toBe(128000);
    provider = azure('prod-east-2', { context_window: 272000 });
    expect(await cw.refresh()).toBe(272000);
    provider = azure('prod-east-2');
    expect(await cw.refresh()).toBe(MODEL_CTX);
    expect(seen).toHaveLength(0);
  });
});

describe('llama.cpp started by PRE', () => {
  // The stand-in llama-server is a script with a "#!" line: not on Windows.
  const maybe = process.platform === 'win32' ? test.skip : test;

  maybe('once the server is up, the window is the one it reports, not the configured size', () => {
    const { execFileSync } = require('child_process');
    const home = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-llama-start-'));
    try {
      const out = execFileSync(process.execPath, [path.join(__dirname, 'helpers', 'llamacpp-start-driver.js')], {
        env: { ...process.env, HOME: home, USERPROFILE: home, PRE_LLAMACPP_AUTOSTART: '' },
        encoding: 'utf-8',
        timeout: 30000,
      });
      const line = out.trim().split('\n').filter(l => l.startsWith('{')).pop();
      const r = JSON.parse(line);
      expect(r.started).toBe(true);
      expect(r.before).toMatchObject({ tokens: 8192, source: 'settings', provider: 'llamacpp' });
      expect(r.after).toMatchObject({ tokens: 2048, source: 'server', provider: 'llamacpp' });
    } finally {
      fs.rmSync(home, { recursive: true, force: true });
    }
  }, 40000);
});

describe('behaviour', () => {
  test('current() never waits: it answers from what is known and looks up in the background', async () => {
    routes['/v1/models/slow'] = { id: 'slow', context_length: 64000 };
    provider = { type: 'openai', base_url: `${base}/v1`, model: 'slow', api_key: '' };
    const changes = [];
    cw.onChange(i => changes.push(i));
    expect(cw.current()).toBe(MODEL_CTX);          // nothing known yet
    await cw.refresh();
    expect(cw.current()).toBe(64000);
    expect(changes).toEqual([{ tokens: 64000, source: 'server', provider: 'openai', model: 'slow' }]);
    const before = seen.length;
    expect(await cw.refresh({ maxAgeMs: 60000 })).toBe(64000); // fresh enough: no new request
    expect(seen.length).toBe(before);
  });

  test('a server that is down costs a bounded wait and leaves a usable number', async () => {
    provider = { type: 'openai', base_url: 'http://127.0.0.1:9/v1', model: 'x', api_key: '' };
    const started = Date.now();
    expect(await cw.refresh({ timeoutMs: 1500 })).toBe(MODEL_CTX);
    expect(Date.now() - started).toBeLessThan(4000);
  });

  test('reading a model entry', () => {
    expect(cw.contextOf({ loaded_context_length: 8192, max_context_length: 1048576 })).toBe(8192);
    expect(cw.contextOf({ top_provider: { context_length: 128000 } })).toBe(128000);
    expect(cw.contextOf({ context_length: '32768' })).toBe(32768);
    expect(cw.contextOf({ context_length: 12 })).toBe(0);
    expect(cw.contextOf(null)).toBe(0);
    expect(cw.knownModel('anthropic/claude-opus-5-5')).toBe(1000000);
    expect(cw.knownModel('o3-mini')).toBe(200000);
    expect(cw.knownModel('solo-model')).toBe(0);
    expect(cw.isLocalHost('localhost')).toBe(true);
    expect(cw.isLocalHost('192.168.1.20')).toBe(true);
    expect(cw.isLocalHost('api.openai.com')).toBe(false);
    // the machine a container runs on, as the container names it
    expect(cw.isLocalHost('host.docker.internal')).toBe(true);
    expect(cw.isLocalHost('host.containers.internal')).toBe(true);
    expect(cw.isLocalHost('HOST.DOCKER.INTERNAL.')).toBe(true);
    expect(cw.isLocalHost('box.home.arpa')).toBe(true);
    expect(cw.isLocalHost('internal.example.com')).toBe(false);
    expect(cw.isLocalHost('api.anthropic.com')).toBe(false);
  });
});
