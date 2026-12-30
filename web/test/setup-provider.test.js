/**
 * setup-provider.js: the helper the installers run when the model lives in
 * LM Studio or behind an API endpoint. It runs here as a real child process
 * with its own home folder, against a fake model server, and is driven the way
 * a person (typed answers) or an installer flag (--yes) would drive it.
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const { spawn } = require('child_process');

const helper = require('../setup-provider');
const SCRIPT = path.join(__dirname, '..', 'setup-provider.js');

let server;
let base;
let routes;
let seen;
let home;

function start() {
  return new Promise((resolve) => {
    server = http.createServer((req, res) => {
      let body = '';
      req.on('data', (c) => { body += c; });
      req.on('end', () => {
        const u = new URL(req.url, 'http://x');
        seen.push({ method: req.method, path: u.pathname, query: u.search, headers: req.headers, body });
        const route = routes[`${req.method} ${u.pathname}`];
        if (!route) { res.writeHead(404, { 'Content-Type': 'application/json' }); return res.end('{"error":{"message":"not found"}}'); }
        const out = typeof route === 'function' ? route({ body, headers: req.headers }) : route;
        res.writeHead(out.status || 200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(out.status ? out.body : out));
      });
    });
    server.listen(0, '127.0.0.1', () => { base = `http://127.0.0.1:${server.address().port}`; resolve(); });
  });
}

/** Run the helper. `answers` are typed lines; resolves { code, out }. */
function run(args, { answers = [], env = {} } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [SCRIPT, ...args], {
      env: { ...process.env, HOME: home, USERPROFILE: home, NO_COLOR: '1', PRE_PROVIDER_API_KEY: '', ...env },
    });
    let out = '';
    child.stdout.on('data', (c) => { out += c; });
    child.stderr.on('data', (c) => { out += c; });
    child.on('error', reject);
    child.on('close', (code) => resolve({ code, out }));
    child.stdin.end(answers.length ? answers.join('\n') + '\n' : '');
  });
}

const saved = () => JSON.parse(fs.readFileSync(path.join(home, '.pre', 'connections.json'), 'utf-8'));
const calls = (prefix) => seen.filter(s => `${s.method} ${s.path}`.startsWith(prefix));
const chatOk = (model) => ({ model, choices: [{ message: { role: 'assistant', content: 'Hi' } }] });

beforeAll(start);
afterAll(() => new Promise(r => server.close(r)));

beforeEach(() => {
  routes = {};
  seen = [];
  home = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-setup-'));
});
afterEach(() => fs.rmSync(home, { recursive: true, force: true }));

jest.setTimeout(30000);

describe('an OpenAI-compatible endpoint', () => {
  beforeEach(() => {
    routes['GET /v1/models'] = { data: [{ id: 'alpha' }, { id: 'beta-large' }, { id: 'text-embedding-3' }] };
    routes['GET /v1/models/beta-large'] = { id: 'beta-large', context_length: 200000 };
    routes['POST /v1/chat/completions'] = ({ body }) => chatOk(JSON.parse(body).model);
  });

  test('asked step by step: lists the models, tests the choice, saves it with the real context window', async () => {
    // style 1 (OpenAI-compatible), an address pasted with the request path, a key, model 2
    const r = await run(['--kind', 'endpoint'], { answers: ['1', `${base}/v1/chat/completions`, 'sk-typed-key', '2'] });
    expect(r.code).toBe(0);
    expect(r.out).toContain(`Using ${base}/v1`);
    expect(r.out).toContain('The endpoint answered (2 models).'); // the embedding model is not offered
    expect(r.out).toContain('It works: beta-large answered.');
    expect(r.out).toContain('Context window:  200,000 tokens (reported by the model server)');
    expect(saved()._provider).toEqual({
      active: 'openai',
      openai: { base_url: `${base}/v1`, api_key: 'sk-typed-key', model: 'beta-large' },
    });
    // No answer limit was requested. Persisting the cloud default here
    // would override automatic budgeting for a local model on every turn.
    expect(require('../src/inference').outputLimit({type:'openai',...saved()._provider.openai})).toBe(65536);
    for (const c of calls('GET /v1/models')) expect(c.headers.authorization).toBe('Bearer sk-typed-key');
    expect(calls('POST /v1/chat/completions')[0].headers.authorization).toBe('Bearer sk-typed-key');
  });

  test('--yes asks nothing; the key comes from the environment, never the command line', async () => {
    const r = await run(['--yes', '--type', 'openai', '--base-url', `${base}/v1`, '--model', 'beta-large'], { env: { PRE_PROVIDER_API_KEY: 'sk-env-key' } });
    expect(r.code).toBe(0);
    expect(r.out).toContain('Test request answered by beta-large.');
    expect(saved()._provider.openai).toMatchObject({ base_url: `${base}/v1`, model: 'beta-large', api_key: 'sk-env-key' });
    expect(r.out).not.toContain('sk-env-key');
  });

  test('--yes without a model: refuses when the endpoint offers several', async () => {
    const r = await run(['--yes', '--type', 'openai', '--base-url', `${base}/v1`]);
    expect(r.code).toBe(2);
    expect(r.out).toContain('--model is required');
    expect(fs.existsSync(path.join(home, '.pre', 'connections.json'))).toBe(false);
  });

  test('a failed test request: enter it again, or save anyway', async () => {
    routes['POST /v1/chat/completions'] = { status: 401, body: { error: { message: 'Incorrect API key provided' } } };
    const again = await run(['--kind', 'endpoint', '--type', 'openai'], { answers: [`${base}/v1`, 'bad', '1', 'b'] });
    expect(again.out).toContain('The test request failed: Incorrect API key provided');
    expect(again.code).toBe(3);
    expect(again.out).toContain('Nothing was changed.');
    expect(fs.existsSync(path.join(home, '.pre', 'connections.json'))).toBe(false);

    const anyway = await run(['--kind', 'endpoint', '--type', 'openai'], { answers: [`${base}/v1`, 'bad', '1', 's'] });
    expect(anyway.code).toBe(0);
    expect(saved()._provider.openai.model).toBe('alpha');
  });

  test('an endpoint that cannot say how big the window is: the person is asked, and "128k" is understood', async () => {
    delete routes['GET /v1/models/beta-large'];
    routes['GET /v1/models'] = { data: [{ id: 'house-blend' }] };
    const r = await run(['--kind', 'endpoint', '--type', 'openai'], { answers: [`${base}/v1`, '', '', 'lots', '128k'] });
    expect(r.code).toBe(0);
    expect(r.out).toContain('does not report this model\'s context window');
    expect(r.out).toContain('Enter a number of tokens');
    expect(saved()._provider.openai.context_window).toBe(128000);
    expect(r.out).toContain('Context window:  128,000 tokens (from the provider settings)');
  });

  test('b at the first question changes nothing', async () => {
    const r = await run(['--kind', 'endpoint'], { answers: ['b'] });
    expect(r.code).toBe(3);
    expect(fs.existsSync(path.join(home, '.pre'))).toBe(false);
  });
});

describe('Anthropic-style and Azure endpoints', () => {
  test('Anthropic: the API root is enough; models, the test and the context window all use the key headers', async () => {
    routes['GET /v1/models'] = { data: [{ type: 'model', id: 'claude-opus-5-5' }, { type: 'model', id: 'claude-haiku-5-5' }], has_more: false };
    routes['GET /v1/models/claude-opus-5-5'] = { id: 'claude-opus-5-5', max_input_tokens: 1000000, max_tokens: 128000 };
    routes['POST /v1/messages'] = { id: 'msg_1', model: 'claude-opus-5-5', content: [{ type: 'text', text: 'Hi' }] };
    const r = await run(['--kind', 'endpoint'], { answers: ['3', base, 'sk-ant-key', '1'] });
    expect(r.code).toBe(0);
    expect(r.out).toContain(`Using ${base}/v1/messages`);
    expect(r.out).toContain('Context window:  1,000,000 tokens (reported by the model server)');
    expect(saved()._provider).toEqual({
      active: 'anthropic',
      anthropic: { base_url: `${base}/v1/messages`, api_key: 'sk-ant-key', model: 'claude-opus-5-5', max_tokens: 4096, api_version: '2023-06-01' },
    });
    for (const c of seen) {
      expect(c.headers['x-api-key']).toBe('sk-ant-key');
      expect(c.headers['anthropic-version']).toBe('2023-06-01');
    }
  });

  test('Azure: deployment name and API version, the api-key header, and a context window given by hand', async () => {
    routes['POST /openai/deployments/prod-gpt/chat/completions'] = chatOk('gpt-x');
    const r = await run(['--yes', '--type', 'azure', '--base-url', `${base}/openai`, '--model', 'prod-gpt', '--api-version', '2025-01-01-preview', '--context', '272000'],
      { env: { PRE_PROVIDER_API_KEY: 'azure-key' } });
    expect(r.code).toBe(0);
    const call = calls('POST /openai/deployments/prod-gpt/chat/completions')[0];
    expect(call.query).toBe('?api-version=2025-01-01-preview');
    expect(call.headers['api-key']).toBe('azure-key');
    expect(saved()._provider.azure).toMatchObject({ base_url: `${base}/openai`, model: 'prod-gpt', api_version: '2025-01-01-preview', context_window: 272000 });
    expect(r.out).toContain('Context window:  272,000 tokens (from the provider settings)');
  });
});

describe('LM Studio', () => {
  const lm = [
    { id: 'small-loaded', type: 'llm', state: 'loaded', max_context_length: 32768, loaded_context_length: 8192 },
    { id: 'big-loaded', type: 'llm', state: 'loaded', max_context_length: 1048576, loaded_context_length: 64000 },
    { id: 'on-disk', type: 'llm', state: 'not-loaded', max_context_length: 262144 },
    { id: 'nomic-embed', type: 'embeddings', state: 'not-loaded', max_context_length: 2048 },
  ];
  beforeEach(() => {
    routes['GET /v1/models'] = { data: lm.map(m => ({ id: m.id })) };
    routes['GET /api/v0/models'] = { data: lm };
    routes['POST /v1/chat/completions'] = ({ body }) => chatOk(JSON.parse(body).model);
  });

  test('offers the loaded model with the most room first, and reads its window from LM Studio', async () => {
    const r = await run(['--kind', 'lmstudio', '--base-url', `${base}/v1`], { answers: [''] });
    expect(r.code).toBe(0);
    expect(r.out).toMatch(/1\) big-loaded {2}\(loaded, 64,000-token context\)\n\s+2\) small-loaded {2}\(loaded, 8,192-token context\)\n\s+3\) on-disk {2}\(not loaded/);
    expect(r.out).not.toContain('nomic-embed');
    expect(saved()._provider.openai).toMatchObject({ base_url: `${base}/v1`, model: 'big-loaded', api_key: '' });
    expect(r.out).toContain('Provider:        LM Studio');
    expect(r.out).toContain('Context window:  64,000 tokens (reported by the model server)');
  });

  test('a model that is not loaded is saved without a test request (which would wait for the load)', async () => {
    const r = await run(['--kind', 'lmstudio', '--base-url', `${base}/v1`], { answers: ['3'] });
    expect(r.code).toBe(0);
    expect(calls('POST /v1/chat/completions')).toHaveLength(0);
    expect(r.out).toContain('loads this model on the first request');
    expect(saved()._provider.openai.model).toBe('on-disk');
    expect(r.out).toContain('PRE reads the real size from the model server once the model is loaded.');
  });

  test('a window too small for PRE is called out', async () => {
    const r = await run(['--kind', 'lmstudio', '--base-url', `${base}/v1`], { answers: ['2'] });
    expect(r.out).toContain('That window is small for PRE');
  });

  test('LM Studio not running: says how to start it and lets the person go back', async () => {
    const r = await run(['--kind', 'lmstudio', '--base-url', 'http://127.0.0.1:9/v1'], { answers: ['b'] });
    expect(r.code).toBe(3);
    expect(r.out).toContain('LM Studio is not answering at http://127.0.0.1:9/v1');
    expect(r.out).toContain('Developer tab');
  });
});

describe('the connections file', () => {
  test('other saved connections are kept, and an unreadable file is set aside rather than overwritten', async () => {
    routes['GET /v1/models'] = { data: [{ id: 'only' }] };
    routes['POST /v1/chat/completions'] = chatOk('only');
    const dir = path.join(home, '.pre');
    fs.mkdirSync(dir, { recursive: true });
    const file = path.join(dir, 'connections.json');

    fs.writeFileSync(file, '\uFEFF' + JSON.stringify({ github_key: 'ghp_keepme' })); // with a byte-order mark
    let r = await run(['--yes', '--base-url', `${base}/v1`]);
    expect(r.code).toBe(0);
    expect(saved().github_key).toBe('ghp_keepme');
    expect(saved()._provider.openai.model).toBe('only');

    fs.writeFileSync(file, '{"github_key": "ghp_half-written');
    r = await run(['--yes', '--base-url', `${base}/v1`]);
    expect(r.code).toBe(0);
    expect(r.out).toContain('could not be read; a copy was kept');
    const kept = fs.readdirSync(dir).filter(f => f.startsWith('connections.json.unreadable-'));
    expect(kept).toHaveLength(1);
    expect(fs.readFileSync(path.join(dir, kept[0]), 'utf-8')).toContain('ghp_half-written');
  });

  test('--show prints the provider in use and its context window', async () => {
    const r = await run(['--show']);
    expect(r.code).toBe(0);
    expect(r.out).toMatch(/Provider:\s+ollama/);
    expect(r.out).toMatch(/Context window:\s+[\d,]+ tokens \(set in ~\/\.pre\/context\)/);
  });
});

describe('what the installers ask of it besides an endpoint', () => {
  const current = async () => {
    const r = await run(['--current']);
    expect(r.code).toBe(0);
    return JSON.parse(r.out.trim().split('\n').pop());
  };

  test('--current: one JSON line; a fresh machine is on PRE\'s own Ollama model', async () => {
    const c = await current();
    expect(c.provider).toBe('ollama');
    expect(c.builtin).toBe(true);
    expect(fs.existsSync(path.join(home, '.pre', 'connections.json'))).toBe(false);   // reading writes nothing
  });

  test('--current after an endpoint was saved: what it is, and never the key', async () => {
    routes['GET /v1/models'] = { data: [{ id: 'only' }] };
    routes['POST /v1/chat/completions'] = chatOk('only');
    await run(['--yes', '--base-url', `${base}/v1`], { env: { PRE_PROVIDER_API_KEY: 'sk-secret-123' } });
    const r = await run(['--current']);
    expect(r.out).not.toContain('sk-secret-123');
    const c = JSON.parse(r.out.trim().split('\n').pop());
    expect(c).toMatchObject({ provider: 'openai', model: 'only', base_url: `${base}/v1`, builtin: false });
    expect(c.label).toBeTruthy();
  });

  test('--kind llamacpp: saves the model (an Ollama tag), port and context window; no server is contacted', async () => {
    const r = await run(['--kind', 'llamacpp', '--model', 'gemma4:26b-a4b-it-q4_K_M', '--port', '8085', '--context', '32768']);
    expect(r.code).toBe(0);
    expect(seen).toHaveLength(0);
    const p = saved()._provider;
    expect(p.active).toBe('llamacpp');
    expect(p.llamacpp).toMatchObject({ model_path: 'gemma4:26b-a4b-it-q4_K_M', port: 8085, base_url: 'http://127.0.0.1:8085', context_size: 32768 });
    expect((await current()).provider).toBe('llamacpp');
  });

  test('--kind llamacpp without --model is refused', async () => {
    const r = await run(['--kind', 'llamacpp']);
    expect(r.code).toBe(2);
    expect(fs.existsSync(path.join(home, '.pre', 'connections.json'))).toBe(false);
  });

  test('--use ollama: back to PRE\'s own model, the endpoint settings are kept for later', async () => {
    routes['GET /v1/models'] = { data: [{ id: 'only' }] };
    routes['POST /v1/chat/completions'] = chatOk('only');
    await run(['--yes', '--base-url', `${base}/v1`], { env: { PRE_PROVIDER_API_KEY: 'sk-secret-123' } });
    const r = await run(['--use', 'ollama']);
    expect(r.code).toBe(0);
    const p = saved()._provider;
    expect(p.active).toBe('ollama');
    expect(p.openai).toMatchObject({ base_url: `${base}/v1`, model: 'only', api_key: 'sk-secret-123' });
  });

  test('--use ollama on a fresh machine changes nothing and says nothing', async () => {
    const r = await run(['--use', 'ollama']);
    expect(r.code).toBe(0);
    expect(r.out.trim()).toBe('');
    expect(fs.existsSync(path.join(home, '.pre', 'connections.json'))).toBe(false);
  });
});

describe('small pieces', () => {
  test('addresses as people paste them', () => {
    expect(helper.normalizeBaseUrl('openai', 'api.openai.com/v1/chat/completions')).toBe('https://api.openai.com/v1');
    expect(helper.normalizeBaseUrl('openai', ' "http://192.168.1.5:8000/v1/" ')).toBe('http://192.168.1.5:8000/v1');
    expect(helper.normalizeBaseUrl('openai', 'localhost:1234/v1')).toBe('http://localhost:1234/v1');
    expect(helper.normalizeBaseUrl('anthropic', 'https://api.anthropic.com')).toBe('https://api.anthropic.com/v1/messages');
    expect(helper.normalizeBaseUrl('anthropic', 'https://r.services.ai.azure.com/anthropic/')).toBe('https://r.services.ai.azure.com/anthropic/v1/messages');
    expect(helper.normalizeBaseUrl('anthropic', 'https://gateway.example/claude')).toBe('https://gateway.example/claude');
    expect(helper.normalizeBaseUrl('azure', 'https://r.openai.azure.com/openai')).toBe('https://r.openai.azure.com/openai');
    expect(helper.normalizeBaseUrl('openai', 'ftp://example.com')).toBe('');
    expect(helper.normalizeBaseUrl('openai', '   ')).toBe('');
  });

  test('guessing the style, reading model lists, reading sizes', () => {
    expect(helper.guessType('https://api.anthropic.com')).toBe('anthropic');
    expect(helper.guessType('https://r.openai.azure.com/openai')).toBe('azure');
    expect(helper.guessType('http://localhost:1234/v1')).toBe('openai');
    expect(helper.modelIds({ data: [{ id: 'a' }, { id: 'a' }, { name: 'models/b' }] })).toEqual(['a', 'b']);
    expect(helper.modelIds({ models: [{ key: 'k' }] })).toEqual(['k']);
    expect(helper.modelIds(null)).toEqual([]);
    expect(helper.parseTokens('32768')).toBe(32768);
    expect(helper.parseTokens('128k')).toBe(128000);
    expect(helper.parseTokens('1M')).toBe(1000000);
    expect(helper.parseTokens('200,000')).toBe(200000);
    expect(helper.parseTokens('lots')).toBe(0);
    expect(helper.parseTokens('12')).toBe(0);
  });
});
