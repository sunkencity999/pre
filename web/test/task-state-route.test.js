// The /api/task-state routes are thin glue over the task-state module. Drive the
// express router's handlers directly with mock req/res (no supertest needed).

const os = require('os');
const path = require('path');
const fs = require('fs');

const TMP = path.join(os.tmpdir(), `pre-tsroute-${process.pid}`);
jest.mock('../src/constants', () => {
  const actual = jest.requireActual('../src/constants');
  const os2 = require('os');
  const p2 = require('path');
  return { ...actual, PRE_DIR: p2.join(os2.tmpdir(), `pre-tsroute-${process.pid}`) };
});

const taskState = require('../src/task-state');
const router = require('../src/routes/task-state');

afterAll(() => { try { fs.rmSync(TMP, { recursive: true, force: true }); } catch {} });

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

describe('/api/task-state routes', () => {
  const SID = 'web:route';

  test('GET returns enabled flag + current state', () => {
    taskState.setPlan(SID, { task: 'goal', plan: ['step 1'], constraints: ['c1'] });
    const res = mockRes();
    handler('get', '/task-state')({ query: { session: SID } }, res);
    expect(res.body.session).toBe(SID);
    expect(res.body).toHaveProperty('enabled');
    expect(res.body.state.steps[0].text).toBe('step 1');
    taskState.clear(SID);
  });

  test('POST saves an edited plan (preserving done flags), DELETE clears it', () => {
    const res = mockRes();
    handler('post', '/task-state')({
      body: { session: SID, task: 'g', steps: [{ text: 'a', done: true }, { text: 'b', done: false }], constraints: [] },
    }, res);
    expect(res.body.success).toBe(true);
    expect(taskState.load(SID).steps.map(s => s.done)).toEqual([true, false]);

    const del = mockRes();
    handler('delete', '/task-state')({ query: { session: SID } }, del);
    expect(del.body.success).toBe(true);
    expect(taskState.load(SID)).toBeNull();
  });

  test('requires a session id', () => {
    const res = mockRes();
    handler('get', '/task-state')({ query: {} }, res);
    expect(res.statusCode).toBe(400);
  });
});
