// Tests for src/router.js classify() tier routing.
// Regression guard: current-events / "as of today" / "update me on" queries
// must route to a TOOL-CAPABLE tier (standard), not the toolless fast tier —
// otherwise the small model fabricates an "I lack real-time access" refusal
// instead of calling web_search. Isolate state via a temp HOME.

const path = require('path');
const realOs = jest.requireActual('os');
const fs = require('fs');

const mockHome = path.join(realOs.tmpdir(), `pre-test-router-classify-${process.pid}`);
fs.mkdirSync(path.join(mockHome, '.pre'), { recursive: true });

jest.mock('os', () => {
  const actual = jest.requireActual('os');
  return { ...actual, homedir: () => mockHome };
});
jest.mock('../src/calibration', () => ({
  loadProfile: () => ({ categories: {} }),
  confidence: () => null,
  categorize: () => [],
  CATEGORIES: {},
  recordToolOutcome: () => {},
}));

const router = require('../src/router');

afterAll(() => {
  try { fs.rmSync(mockHome, { recursive: true, force: true }); } catch {}
});

beforeEach(() => {
  router.resetConfig(); // defaults: enabled, fast_model set, frontier off
});

describe('router.classify — current-events queries need tools (standard tier)', () => {
  const currentEvents = [
    'Update me on the Iran war situation as of today please.',
    'What is the latest on the Iran conflict?',
    'Catch me up on the news',
    'current situation in Gaza',
    "what's the latest with the election",
    'as of today, who is winning?',
    'recent developments in the ceasefire talks',
  ];

  for (const msg of currentEvents) {
    test(`routes to standard: "${msg}"`, () => {
      const r = router.classify(msg, { hasHistory: false });
      expect(r.tier).toBe('standard');
    });
  }
});

describe('router.classify — machine-awareness (Mechanic/Drift) needs tools', () => {
  const machineAware = [
    'is 95% CPU normal right now?',
    'is my memory usage normal?',
    'what changed on this box since last week',
    'what drifted on the server since Tuesday',
    'why is my machine so slow today',
    'should I be worried about this VRAM usage?',
    "what's my baseline for disk usage",
  ];

  for (const msg of machineAware) {
    test(`routes to standard: "${msg}"`, () => {
      const r = router.classify(msg, { hasHistory: false });
      expect(r.tier).toBe('standard');
    });
  }

  // Guard against over-firing: these superficially resemble the patterns but
  // are NOT machine-awareness queries and should stay fast.
  const notMachine = ['is this a good idea', 'define normal distribution'];
  for (const msg of notMachine) {
    test(`does NOT over-match: "${msg}" stays fast`, () => {
      const r = router.classify(msg, { hasHistory: false });
      expect(r.tier).toBe('fast');
    });
  }
});

describe('router.classify — simple queries still go fast (no regression)', () => {
  const simple = [
    'what is 2 + 2',
    'hello',
    'thanks',
    'what is the capital of France',
    'define entropy',
  ];

  for (const msg of simple) {
    test(`routes to fast: "${msg}"`, () => {
      const r = router.classify(msg, { hasHistory: false });
      expect(r.tier).toBe('fast');
    });
  }
});

describe('router.classify — Checkride hand-off', () => {
  const checkride = require('../src/checkride');
  const dir = path.join(mockHome, 'checkride-router');
  const provider = { type: 'ollama' };
  const key = checkride.describeProvider(provider).key;
  // A measured low rating for calendar work, a good one for files.
  const writeResults = () => {
    const now = new Date().toISOString();
    const cases = [];
    const results = {};
    const add = (kind, n, score) => {
      for (let i = 0; i < n; i++) {
        const id = `c_${kind}_${i}`;
        cases.push({ id, type: 'step', kind, at: now, source: 'pre', session: 's', task: 't', messages: [], expect: [] });
        results[id] = { type: 'step', at: now, kind, score, pass: score >= 0.6, attempts: 2, did: '' };
      }
    };
    add('calendar', 4, 0.2);
    add('file_ops', 4, 0.9);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, 'cases.json'), JSON.stringify({ built: now, steps: cases, squawks: [] }));
    fs.writeFileSync(path.join(dir, 'results.json'), JSON.stringify({ [key]: { label: 'test', local: true, cases: results, history: [] } }));
  };

  beforeEach(() => {
    checkride._reset();
    checkride._setDir(dir);
    checkride._deps.getProvider = () => provider;
    fs.rmSync(dir, { recursive: true, force: true });
    writeResults();
    router.saveConfig({ ...router.getConfig(), frontier_enabled: true });
  });

  const calendarAsk = 'Move my meeting with the team on the calendar to Friday afternoon';

  test('off by default: a low rating changes nothing', () => {
    expect(checkride.ratingFor('calendar')).toMatchObject({ level: 'low', score: 20 });
    expect(router.classify(calendarAsk, {}).tier).not.toBe('frontier');
  });

  test('on: work the model is measured low on goes to the frontier tier, and says why', () => {
    checkride.setConfig({ hand_off: { enabled: true, below: 50 } });
    const r = router.classify(calendarAsk, {});
    expect(r.tier).toBe('frontier');
    expect(r.calibrationNote).toBe('Routed to frontier: checkride rates calendar work 20 of 100');
    expect(r.checkride).toEqual({ kind: 'calendar', score: 20 });
    // Work it is rated for stays where it was.
    expect(router.classify('Read the file notes.txt in this folder for me', {}).tier).not.toBe('frontier');
  });

  test('on, but no frontier tier: nothing to hand off to', () => {
    checkride.setConfig({ hand_off: { enabled: true, below: 50 } });
    router.saveConfig({ ...router.getConfig(), frontier_enabled: false });
    expect(router.classify(calendarAsk, {}).tier).not.toBe('frontier');
  });

  test('a tier asked for by name is left alone', () => {
    checkride.setConfig({ hand_off: { enabled: true, below: 50 } });
    expect(router.classify('@standard ' + calendarAsk, {}).tier).toBe('standard');
  });
});
