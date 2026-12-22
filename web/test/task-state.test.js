// Per-task state artifact: the harness owns the plan + constraints and
// re-surfaces the UNFINISHED ones each turn so a mid-tier model can't drop them.

const os = require('os');
const path = require('path');
const fs = require('fs');

const TMP = path.join(os.tmpdir(), `pre-taskstate-${process.pid}`);
// Keep every real constant (transitive modules need MEMORY_DIR etc.) and only
// point PRE_DIR — which task-state derives its dir from — at a temp location.
jest.mock('../src/constants', () => {
  const actual = jest.requireActual('../src/constants');
  const os2 = require('os');
  const p2 = require('path');
  return { ...actual, PRE_DIR: p2.join(os2.tmpdir(), `pre-taskstate-${process.pid}`) };
});

const taskState = require('../src/task-state');
const { buildToolDefs } = require('../src/tools-defs');

afterAll(() => { try { fs.rmSync(TMP, { recursive: true, force: true }); } catch {} });

describe('task-state live broadcast (plan panel)', () => {
  const SID = 'web:live';
  let events;
  beforeEach(() => { events = []; taskState.setBroadcast((ev) => events.push(ev)); });
  afterEach(() => { taskState.setBroadcast(null); taskState.clear(SID); });

  test('save/update/clear each broadcast a task_state event with the session + state', () => {
    taskState.setPlan(SID, { task: 'Ship it', plan: ['a', 'b'], constraints: ['fast'] });
    taskState.update(SID, { steps: ['a'] });
    taskState.clear(SID);
    expect(events.map(e => e.type)).toEqual(['task_state', 'task_state', 'task_state']);
    expect(events[0].sessionId).toBe(SID);
    expect(events[1].state.steps.map(s => s.done)).toEqual([true, false]);
    expect(events[2].state).toBeNull();
  });

  test('setPlan preserves done flags on {text,done} items (the panel edit path)', () => {
    taskState.setPlan(SID, {
      plan: [{ text: 'read', done: true }, { text: 'write', done: false }],
      constraints: [{ text: 'tests pass', done: true }],
    });
    const s = taskState.load(SID);
    expect(s.steps.map(x => x.done)).toEqual([true, false]);
    expect(s.constraints[0].done).toBe(true);
  });
});

describe('task-state module', () => {
  const SID = 'web:general';
  afterEach(() => taskState.clear(SID));

  test('setPlan records steps + constraints; renderPending lists everything while open', () => {
    taskState.setPlan(SID, {
      task: 'Refactor auth',
      plan: ['read auth.js', 'extract helper', 'add test'],
      constraints: ['under 20 lines', 'must pass tests'],
    });
    const pending = taskState.renderPending(taskState.load(SID));
    expect(pending).toContain('Goal: Refactor auth');
    expect(pending).toContain('under 20 lines');
    expect(pending).toContain('read auth.js');
    expect(pending).toMatch(/0\/3 steps, 0\/2 constraints/);
  });

  test('update marks items done by index and by substring; only unfinished remain', () => {
    taskState.setPlan(SID, {
      plan: ['read auth.js', 'extract helper', 'add test'],
      constraints: ['under 20 lines', 'must pass tests'],
    });
    taskState.update(SID, { steps: [1, 'extract'], constraints: ['must pass'] });
    const pending = taskState.renderPending(taskState.load(SID));
    expect(pending).not.toContain('read auth.js');
    expect(pending).not.toContain('extract helper');
    expect(pending).not.toContain('must pass tests');
    expect(pending).toContain('add test');
    expect(pending).toContain('under 20 lines');
    expect(pending).toMatch(/2\/3 steps, 1\/2 constraints/);
  });

  test('renderPending is empty once everything is done (no noise when complete)', () => {
    taskState.setPlan(SID, { plan: ['only step'], constraints: ['only constraint'] });
    taskState.update(SID, { steps: [1], constraints: [1] });
    expect(taskState.renderPending(taskState.load(SID))).toBe('');
  });

  test('update on a nonexistent task returns null; load of missing is null', () => {
    expect(taskState.load('web:does-not-exist')).toBeNull();
    expect(taskState.update('web:does-not-exist', { steps: [1] })).toBeNull();
  });

  test('clear removes the artifact', () => {
    taskState.setPlan(SID, { plan: ['x'] });
    expect(taskState.load(SID)).not.toBeNull();
    taskState.clear(SID);
    expect(taskState.load(SID)).toBeNull();
  });
});

describe('task_state tool definition is opt-in', () => {
  const has = () => buildToolDefs({}).some(t => t.function?.name === 'task_state');

  test('absent by default', () => {
    delete process.env.PRE_TASK_STATE;
    expect(has()).toBe(false);
  });

  test('present when PRE_TASK_STATE=1', () => {
    process.env.PRE_TASK_STATE = '1';
    expect(has()).toBe(true);
    delete process.env.PRE_TASK_STATE;
  });
});
