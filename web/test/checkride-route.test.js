// The /api/checkride routes are thin glue over src/checkride.js. Drive the
// express router's handlers directly with mock req/res (no supertest needed).

const fs = require('fs');
const os = require('os');
const path = require('path');

const checkride = require('../src/checkride');
const router = require('../src/routes/checkride');

const TMP = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-checkride-route-'));
const SESSIONS = path.join(TMP, 'sessions');

function handler(method, routePath) {
  const layer = router.stack.find(l => l.route && l.route.path === routePath && l.route.methods[method]);
  return layer.route.stack[0].handle;
}
function mockRes() {
  const res = { statusCode: 200, body: null };
  res.status = (c) => { res.statusCode = c; return res; };
  res.json = (b) => { res.body = b; return res; };
  return res;
}
async function call(method, routePath, req = {}) {
  const res = mockRes();
  await handler(method, routePath)({ body: {}, query: {}, params: {}, ...req }, res);
  return res;
}

const tc = (name, args) => ({ function: { name, arguments: args } });

beforeEach(() => {
  fs.rmSync(TMP, { recursive: true, force: true });
  fs.mkdirSync(SESSIONS, { recursive: true });
  const lines = [];
  for (let i = 0; i < 3; i++) {
    lines.push({ role: 'user', content: `Open the notes file number ${i}` });
    lines.push({ role: 'assistant', content: '', tool_calls: [tc('read_file', { path: `/notes/n${i}.md` })] });
    lines.push({ role: 'tool', content: '<tool_response name="read_file">\nnotes\n</tool_response>' });
    lines.push({ role: 'assistant', content: `Here are the notes of file ${i}.` });
  }
  // The file is named as PRE names it: ':' is written '--' on Windows (sessions.js).
  const file = (process.platform === 'win32' ? 'web--general' : 'web:general') + '.jsonl';
  fs.writeFileSync(path.join(SESSIONS, file), lines.map(l => JSON.stringify(l)).join('\n') + '\n');

  checkride._reset();
  checkride._setDir(path.join(TMP, 'checkride'));
  Object.assign(checkride._deps, {
    streamChat: async (opts) => {
      const last = [...opts.messages].reverse().find(m => m.role === 'user');
      const m = /number (\d)/.exec(last.content);
      return { response: '', toolCalls: [tc('read_file', { path: `/notes/n${m ? m[1] : 9}.md` })] };
    },
    parseTextToolCalls: () => null,
    runWithProviderOverride: (_p, fn) => fn(),
    getProvider: () => ({ type: 'openai', base_url: 'http://localhost:1234/v1', model: 'm1' }),
    buildSystemPrompt: () => 'SYSTEM',
    buildToolDefs: () => [{ function: { name: 'read_file' } }],
    contextTokens: () => 32000,
    estimateTokens: (messages) => Math.ceil(JSON.stringify(messages).length / 4),
    slots: () => ({ waitForIdle: async () => {}, acquireSlot: async () => ({ release() {} }), isUserActive: () => false }),
    aliases: () => ({}),
    loadedModels: async () => [{ model: 'm1', ctx: 32000 }, { model: 'm2', ctx: 8192 }],
    now: () => Date.now(),
    sessionsDir: () => SESSIONS,
    claudeDir: () => path.join(TMP, 'none-a'),
    codexDir: () => path.join(TMP, 'none-b'),
  });
});

afterAll(() => { fs.rmSync(TMP, { recursive: true, force: true }); });

describe('/api/checkride routes', () => {
  test('GET /checkride gives the panel everything before anything has run', async () => {
    const res = await call('get', '/checkride');
    expect(res.statusCode).toBe(200);
    expect(res.body.model).toMatchObject({ key: 'openai:m1', local: true });
    expect(res.body.ratings).toMatchObject({ overall: null, kinds: [] });
    expect(res.body.sources.pre).toEqual({ found: 1, on: true });
    expect(res.body.status).toMatchObject({ active: false });
    expect(res.body).toHaveProperty('frontier');
    // Settings never carry anything about the model server beyond its name.
    expect(JSON.stringify(res.body)).not.toMatch(/base_url|api_key/);
  });

  test('build, run, then ratings, cases of a kind, summary and logbook', async () => {
    const built = await call('post', '/checkride/build');
    expect(built.body).toMatchObject({ success: true, cases: { total: 3 } });

    const run = await call('post', '/checkride/run', { body: { mode: 'quick' } });
    expect(run.body).toMatchObject({ success: true, total: 3, model: { key: 'openai:m1' } });
    expect((await call('post', '/checkride/run', { body: { mode: 'quick' } })).statusCode).toBe(409);
    await checkride._state.run.promise;

    expect((await call('get', '/checkride/status')).body).toMatchObject({ active: false, phase: 'complete', done: 3 });

    const overview = (await call('get', '/checkride')).body;
    expect(overview.ratings.overall).toBe(100);
    expect(overview.ratings.kinds).toEqual([expect.objectContaining({ kind: 'file_ops', label: 'Files', score: 100, n: 3, level: 'rated' })]);

    const kind = (await call('get', '/checkride/kind/:kind', { params: { kind: 'file_ops' } })).body;
    expect(kind.cases).toHaveLength(3);
    expect(kind.cases[0]).toMatchObject({ score: 100, pass: true, expected: [expect.stringMatching(/^read /)] });

    const summary = (await call('get', '/checkride/summary')).body;
    expect(summary).toMatchObject({ overall: 100, n: 3, level: 'rated', cases: 3, squawks: { total: 0, open: 0 } });
    expect(summary.unseen).toMatchObject({ mode: 'quick', overall: 100, seen: false });

    expect((await call('post', '/checkride/logbook/seen')).body.success).toBe(true);
    expect((await call('get', '/checkride/summary')).body.unseen).toBeNull();
  });

  test('GET /checkride/models lists what is already loaded', async () => {
    const res = await call('get', '/checkride/models');
    expect(res.body.models.map(m => m.key)).toEqual(['openai:m1', 'openai:m2']);
  });

  test('POST /checkride/config saves settings; POST /checkride/stop with nothing running', async () => {
    const res = await call('post', '/checkride/config', { body: { ask_first: { enabled: true, below: 55 } } });
    expect(res.body.config.ask_first).toEqual({ enabled: true, below: 55 });
    expect((await call('post', '/checkride/stop')).body).toEqual({ success: true, stopped: false });
  });

  test('a reply is flagged by what it said, or by the request it answered; a squawk can be dismissed', async () => {
    const byText = await call('post', '/checkride/squawks', {
      body: { session: 'web:general', match: 'Here are the notes of file 1.', note: 'Summarize, do not paste' },
    });
    expect(byText.body.squawk).toMatchObject({ origin: 'flagged', note: 'Summarize, do not paste', task: 'Open the notes file number 1' });

    const byRequest = await call('post', '/checkride/squawks', {
      body: { session: 'web:general', match: '', request: 'Open the notes file number 0', note: '' },
    });
    expect(byRequest.body.squawk.task).toBe('Open the notes file number 0');
    expect(byRequest.body.squawk.wrong).toBe('read /notes/n0.md');

    const listed = (await call('get', '/checkride')).body.squawks;
    expect(listed).toHaveLength(2);
    const gone = await call('delete', '/checkride/squawks/:id', { params: { id: byText.body.squawk.id } });
    expect(gone.body.success).toBe(true);
    expect((await call('get', '/checkride')).body.squawks).toHaveLength(1);
  });

  test('errors carry their status', async () => {
    expect((await call('post', '/checkride/squawks', { body: {} })).statusCode).toBe(400);
    const bad = await call('post', '/checkride/run', { body: { mode: 'quick', model: 'openai:nope' } });
    expect(bad.statusCode).toBe(400);
    expect(bad.body.error).toMatch(/not loaded/i);
  });
});
