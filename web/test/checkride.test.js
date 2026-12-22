// Checkride: building the test set, replaying it against a model, ratings,
// squawks and the logbook. The model, the session folders and the clock are
// replaced; nothing here talks to a model server or reads the real home.

const fs = require('fs');
const os = require('os');
const path = require('path');

const checkride = require('../src/checkride');

const TMP = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-checkride-'));
const SESSIONS = path.join(TMP, 'sessions');
const CLAUDE = path.join(TMP, 'claude-projects');
const CODEX = path.join(TMP, 'codex-sessions');

const call = (name, args) => ({ function: { name, arguments: args } });
const toolMsg = (name, text) => ({ role: 'tool', content: `<tool_response name="${name}">\n${text}\n</tool_response>` });
const jsonl = (lines) => lines.map(l => JSON.stringify(l)).join('\n') + '\n';

// Rounds of shell, code and file work, plus one correction (find → fd).
// PRE names a session's file after the session; on Windows, where a file name
// cannot hold ':', it writes '--' instead (sessions.js). The tests do the same.
const sessionFile = (id) => (process.platform === 'win32' ? id.replace(/:/g, '--') : id) + '.jsonl';

function writePreSession(name = sessionFile('web:general')) {
  const lines = [];
  for (let i = 0; i < 4; i++) {
    lines.push({ role: 'user', content: `Show the status of repo ${i}` });
    lines.push({ role: 'assistant', content: '', tool_calls: [call('bash', { command: `cd /repo${i} && git status --short` })] });
    lines.push(toolMsg('bash', ' M a.js'));
    lines.push({ role: 'assistant', content: 'One file changed.' });
  }
  for (let i = 0; i < 4; i++) {
    lines.push({ role: 'user', content: `Open the notes file number ${i}` });
    lines.push({ role: 'assistant', content: '', tool_calls: [call('read_file', { path: `/notes/n${i}.md` })] });
    lines.push(toolMsg('read_file', 'notes'));
    lines.push({ role: 'assistant', content: 'Here are the notes.' });
  }
  lines.push({ role: 'user', content: 'List the js files in src' });
  lines.push({ role: 'assistant', content: '', tool_calls: [call('bash', { command: 'find src -name "*.js"' })] });
  lines.push(toolMsg('bash', 'src/a.js'));
  lines.push({ role: 'assistant', content: 'Here they are.' });
  lines.push({ role: 'user', content: 'No, that\'s wrong: use fd, not find' });
  lines.push({ role: 'assistant', content: '', tool_calls: [call('bash', { command: 'fd -e js src' })] });
  lines.push(toolMsg('bash', 'src/a.js'));
  lines.push({ role: 'assistant', content: 'Done.' });
  fs.mkdirSync(SESSIONS, { recursive: true });
  fs.writeFileSync(path.join(SESSIONS, name), jsonl(lines));
}

function writeClaudeTranscript() {
  const dir = path.join(CLAUDE, '-repo');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'abc.jsonl'), jsonl([
    { type: 'api-request-blob', message: { role: 'user', content: [{ type: 'text', text: 'big and of no interest' }] } },
    { type: 'user', message: { content: 'Search the web for the release notes' }, cwd: '/repo', timestamp: '2026-12-02T09:00:00Z' },
    { type: 'assistant', message: { content: [{ type: 'tool_use', id: 't1', name: 'WebSearch', input: { query: 'release notes' } }] } },
    { type: 'user', message: { content: [{ type: 'tool_result', tool_use_id: 't1', content: 'results' }] } },
    { type: 'assistant', message: { content: [{ type: 'text', text: 'Found them.' }] } },
  ]));
}

// What the stand-in model does: looks at the last request and picks a step.
let model;
let seen;
function fakeModel(opts) {
  seen.push(opts);
  const lastUser = [...opts.messages].reverse().find(m => m.role === 'user');
  return Promise.resolve(model(lastUser ? lastUser.content : '', opts));
}
const goodModel = (text) => {
  let m;
  if ((m = /status of repo (\d)/.exec(text))) return { response: '', toolCalls: [call('bash', { command: `git -C /repo${m[1]} status` })] };
  if ((m = /notes file number (\d)/.exec(text))) return { response: '', toolCalls: [call('read_file', { path: `/notes/n${m[1]}.md` })] };
  if (/List the js files/.test(text)) return { response: '', toolCalls: [call('bash', { command: 'fd -e js src' })] };
  if (/use fd/.test(text)) return { response: '', toolCalls: [call('bash', { command: 'fd -e js src' })] };
  if (/release notes/.test(text)) return { response: '', toolCalls: [call('web_search', { query: 'release notes' })] };
  return { response: 'I am not sure.', toolCalls: null };
};
const stubbornModel = (text) => {
  if (/List the js files/.test(text)) return { response: '', toolCalls: [call('bash', { command: 'find src -name "*.js"' })] };
  return goodModel(text);
};

let provider;
let now;
let userActive;

beforeEach(() => {
  fs.rmSync(TMP, { recursive: true, force: true });
  fs.mkdirSync(TMP, { recursive: true });
  checkride._reset();
  checkride._setDir(path.join(TMP, 'checkride'));
  provider = { type: 'openai', base_url: 'http://localhost:1234/v1', model: 'm1' };
  now = Date.parse('2026-12-18T10:00:00Z');
  userActive = false;
  model = goodModel;
  seen = [];
  Object.assign(checkride._deps, {
    streamChat: fakeModel,
    parseTextToolCalls: () => null,
    runWithProviderOverride: (p, fn) => { seen.push({ override: p }); return fn(); },
    getProvider: () => provider,
    buildSystemPrompt: () => 'SYSTEM PROMPT',
    buildToolDefs: () => [{ function: { name: 'bash' } }, { function: { name: 'read_file' } }, { function: { name: 'request_tools' } }],
    contextTokens: () => 32000,
    estimateTokens: (messages) => Math.ceil(JSON.stringify(messages).length / 4),
    slots: () => ({
      waitForIdle: () => Promise.resolve(),
      acquireSlot: () => Promise.resolve({ release() {} }),
      isUserActive: () => userActive,
    }),
    aliases: () => ({ shell: 'bash' }),
    loadedModels: async () => [{ model: 'm1', ctx: 32000 }, { model: 'm2', ctx: 16000 }, { model: 'text-embedding-nomic', ctx: 2048 }],
    now: () => now,
    sessionsDir: () => SESSIONS,
    claudeDir: () => CLAUDE,
    codexDir: () => CODEX,
  });
  checkride._timeouts.attempt = 2000;
  writePreSession();
  // Session files are "now"; keep them inside the history window.
  now = Date.now();
});

afterAll(() => {
  fs.rmSync(TMP, { recursive: true, force: true });
});

async function runAndWait(opts) {
  const started = await checkride.start(opts);
  await checkride._state.run.promise;
  return started;
}

describe('settings', () => {
  test('defaults: only PRE\'s own sessions, nothing automatic, nothing sent off this machine', () => {
    const c = checkride.getConfig();
    expect(c.sources).toEqual({ pre: true, claude_code: false, codex: false });
    expect(c.nightly.enabled).toBe(false);
    expect(c.ask_first.enabled).toBe(false);
    expect(c.hand_off.enabled).toBe(false);
    expect(c.allow_remote).toBe(false);
  });

  test('changes are merged, clamped and saved', () => {
    const c = checkride.setConfig({ sources: { claude_code: true }, repeats: 99, nightly: { enabled: true, hour: 30 }, junk: 1 });
    expect(c.sources).toEqual({ pre: true, claude_code: true, codex: false });
    expect(c.repeats).toBe(5);
    expect(c.nightly).toEqual({ enabled: true, hour: 23 });
    expect(c.junk).toBeUndefined();
    checkride._setDir(path.join(TMP, 'checkride')); // drop the cache: read it back from disk
    expect(checkride.getConfig().sources.claude_code).toBe(true);
  });
});

describe('naming the model', () => {
  test('says which model and whether it is on this machine or network', () => {
    expect(checkride.describeProvider({ type: 'ollama' })).toMatchObject({ key: 'ollama:pre-gemma4', local: true });
    expect(checkride.describeProvider({ type: 'llamacpp', model_path: '/models/qwen-q8.gguf' })).toMatchObject({ key: 'llamacpp:qwen-q8', local: true });
    expect(checkride.describeProvider({ type: 'openai', base_url: 'http://host.docker.internal:1234/v1', model: 'q' })).toMatchObject({ key: 'openai:q', local: true });
    expect(checkride.describeProvider({ type: 'openai', base_url: 'https://api.openai.com/v1', model: 'gpt' })).toMatchObject({ local: false });
    expect(checkride.describeProvider({ type: 'anthropic', model: 'claude' })).toMatchObject({ key: 'anthropic:claude', local: false });
  });

  test('offers only models the server already has loaded', async () => {
    const list = await checkride.candidates();
    expect(list.map(m => m.key)).toEqual(['openai:m1', 'openai:m2']);
    expect(list[0]).toMatchObject({ current: true, ctx: 32000 });
    await expect(checkride.start({ model: 'openai:not-loaded' })).rejects.toMatchObject({ status: 400 });
  });
});

describe('building the test set', () => {
  test('reads PRE sessions into cases and a squawk', async () => {
    const summary = await checkride.build();
    expect(summary.total).toBe(9); // 4 shell + 4 file + the redo
    expect(summary.squawks).toBe(1);
    expect(summary.byKind).toEqual({ code: 4, file_ops: 5 });
    expect(summary.read).toEqual({ pre: 1, claude_code: 0, codex: 0 });
  });

  test('another harness\'s transcripts are read only when that source is turned on', async () => {
    writeClaudeTranscript();
    let summary = await checkride.build();
    expect(summary.bySource).toEqual({ pre: 9 });
    expect(checkride.overview().sources.claude_code).toEqual({ found: 1, on: false });

    checkride.setConfig({ sources: { claude_code: true } });
    expect(checkride.overview().stale).toBe(true);
    summary = await checkride.build();
    expect(summary.bySource).toEqual({ pre: 9, 'claude-code': 1 });
    expect(summary.byKind.web).toBe(1);
  });

  test('old sessions are left out', async () => {
    const old = new Date(Date.now() - 200 * 24 * 3600 * 1000);
    fs.utimesSync(path.join(SESSIONS, sessionFile('web:general')), old, old);
    const summary = await checkride.build();
    expect(summary.total).toBe(0);
  });
});

describe('a run', () => {
  test('replays cases, scores them and rates each kind of work', async () => {
    checkride.setConfig({ quick_sample: 20 });
    const events = [];
    checkride.init({ broadcast: (e) => events.push(e) });
    const started = await runAndWait({ mode: 'quick' });
    expect(started.model).toMatchObject({ key: 'openai:m1' });
    expect(checkride.status()).toMatchObject({ active: false, phase: 'complete', done: 10, total: 10 });

    const o = checkride.overview();
    expect(o.ratings.overall).toBeGreaterThanOrEqual(85);
    expect(o.ratings.n).toBe(9);
    const kinds = Object.fromEntries(o.ratings.kinds.map(k => [k.kind, k]));
    expect(kinds.code).toMatchObject({ n: 4, level: 'rated' });
    expect(kinds.file_ops).toMatchObject({ n: 5, level: 'rated', score: 100 });

    expect(events.some(e => e.type === 'checkride' && e.phase === 'running' && e.done === 5)).toBe(true);
    expect(events[events.length - 1]).toMatchObject({ type: 'checkride', phase: 'complete' });
    checkride.shutdown();
  });

  test('sends the recorded conversation and PRE\'s tools, minus the harness\'s own', async () => {
    await runAndWait({ mode: 'quick' });
    const req = seen.find(x => x.messages);
    expect(req.messages[0]).toEqual({ role: 'system', content: 'SYSTEM PROMPT' });
    expect(req.tools.map(t => t.function.name)).toEqual(['bash', 'read_file']);
    expect(req.maxTokens).toBeLessThanOrEqual(4096);
    expect(req.think).toBe(false);
  });

  test('a model that answers in words where a step was due scores nothing there', async () => {
    model = (text) => (/status of repo/.test(text) ? { response: 'It looks clean.', toolCalls: null } : goodModel(text));
    await runAndWait({ mode: 'quick' });
    const kinds = Object.fromEntries(checkride.overview().ratings.kinds.map(k => [k.kind, k]));
    expect(kinds.code).toMatchObject({ score: 0, level: 'low' });
    expect(kinds.file_ops.score).toBe(100);
    const details = checkride.kindDetails('code');
    expect(details[0]).toMatchObject({ did: 'answered in words', score: 0, pass: false });
    expect(details[0].expected[0]).toMatch(/^run `cd \/repo\d && git status --short`$/);
  });

  test('tool names the model writes as aliases are understood', async () => {
    model = (text) => {
      const m = /status of repo (\d)/.exec(text);
      return m ? { response: '', toolCalls: [call('shell', JSON.stringify({ command: `git status` }))] } : goodModel(text);
    };
    await runAndWait({ mode: 'quick' });
    const kinds = Object.fromEntries(checkride.overview().ratings.kinds.map(k => [k.kind, k]));
    expect(kinds.code.score).toBeGreaterThanOrEqual(70);
  });

  test('only one run at a time', async () => {
    let release;
    model = () => new Promise((resolve) => { release = () => resolve({ response: '', toolCalls: null }); });
    await checkride.start({ mode: 'quick' });
    await expect(checkride.start({ mode: 'quick' })).rejects.toMatchObject({ status: 409 });
    checkride.stop();
    release();
    await checkride._state.run.promise;
    expect(checkride.status().phase).toBe('cancelled');
  });

  test('Stop keeps what was finished', async () => {
    let n = 0;
    model = (text) => { if (++n === 4) checkride.stop(); return goodModel(text); };
    await runAndWait({ mode: 'quick' });
    expect(checkride.status()).toMatchObject({ phase: 'cancelled' });
    expect(checkride.overview().ratings.n).toBeGreaterThanOrEqual(3);
    expect(checkride.overview().ratings.n).toBeLessThan(9);
  });

  test('three failed requests in a row end the run with the server\'s message', async () => {
    model = () => { throw new Error('Remote API error: model crashed'); };
    await runAndWait({ mode: 'quick' });
    const st = checkride.status();
    expect(st.phase).toBe('failed');
    expect(st.message).toMatch(/three requests in a row failed: Remote API error: model crashed/);
    expect(st.done).toBeLessThanOrEqual(3);
  });

  test('a model whose window cannot hold PRE\'s prompt is told so, not scored zero', async () => {
    checkride._deps.loadedModels = async () => [{ model: 'm1', ctx: 600 }];
    checkride._deps.buildSystemPrompt = () => 'x'.repeat(4000);
    await runAndWait({ mode: 'quick' });
    const st = checkride.status();
    expect(st.phase).toBe('failed');
    expect(st.message).toMatch(/No case could be run: PRE's own instructions and tool list/);
    expect(checkride.overview().ratings.overall).toBeNull();
    expect(seen.filter(x => x.messages)).toHaveLength(0);
  });

  test('a long conversation is cut to fit before it is sent', () => {
    const messages = [
      { role: 'user', content: 'earlier request' },
      { role: 'assistant', content: 'earlier answer' },
      { role: 'user', content: 'the request' },
      { role: 'assistant', content: '', tool_calls: [call('read_file', { path: 'big' })] },
      { role: 'tool', content: 'y'.repeat(8000) },
    ];
    const fitted = checkride.fitMessages(messages, 700);
    expect(fitted[0].content).toBe('the request');
    expect(fitted[2].content.length).toBeLessThan(4200);
    expect(checkride.fitMessages([{ role: 'user', content: 'z'.repeat(9000) }], 100)).toBeNull();
  });

  test('no history, no run', async () => {
    fs.rmSync(SESSIONS, { recursive: true, force: true });
    await expect(checkride.start({ mode: 'quick' })).rejects.toMatchObject({ status: 400, message: expect.stringMatching(/no test cases yet/i) });
    expect(checkride.status().active).toBe(false);
  });
});

describe('where the test goes', () => {
  test('a model that is not on this machine or network is refused unless allowed', async () => {
    provider = { type: 'openai', base_url: 'https://api.example.com/v1', model: 'cloud' };
    checkride._deps.loadedModels = async () => [];
    await expect(checkride.start({ mode: 'quick' })).rejects.toMatchObject({ status: 403 });
    expect(seen).toHaveLength(0);

    checkride.setConfig({ allow_remote: true });
    await runAndWait({ mode: 'quick' });
    expect(checkride.status().phase).toBe('complete');
  });

  test('another loaded model is tested through a provider override, and compared on shared cases', async () => {
    checkride.setConfig({ quick_sample: 20 });
    await runAndWait({ mode: 'quick' });
    seen = [];
    model = stubbornModel;
    const started = await runAndWait({ mode: 'quick', model: 'openai:m2' });
    expect(started.model.key).toBe('openai:m2');
    expect(seen.filter(x => x.override).every(x => x.override.model === 'm2')).toBe(true);
    expect(seen.filter(x => x.override).length).toBe(10);

    const models = checkride.overview().models;
    expect(models.map(m => m.key)).toEqual(['openai:m1', 'openai:m2']);
    expect(models[0].current).toBe(true);
    expect(models[1].shared).toMatchObject({ n: 9, kindsTotal: 2 });
    // The current model's ratings are untouched by the other model's run.
    expect(checkride.overview().ratings.n).toBe(9);
  });
});

describe('squawks', () => {
  test('a correction is cleared when the model now takes the right step', async () => {
    await checkride.build();
    expect(checkride.listSquawks()[0]).toMatchObject({ status: 'untested', testable: true, wrong: 'run `find src -name "*.js"`', right: 'run `fd -e js src`' });

    model = stubbornModel;
    await runAndWait({ mode: 'squawks' });
    expect(checkride.listSquawks()[0]).toMatchObject({ status: 'open', passes: 0, attempts: 2, verdict: 'repeated', did: 'run `find src -name "*.js"`' });
    let entry = checkride.logbook().entries[0];
    expect(entry.open).toHaveLength(1);
    expect(entry.cleared).toHaveLength(0);

    model = goodModel;
    now += 60000;
    await runAndWait({ mode: 'squawks' });
    expect(checkride.listSquawks()[0]).toMatchObject({ status: 'cleared', passes: 2, attempts: 2, verdict: 'right' });
    entry = checkride.logbook().entries[0];
    expect(entry.cleared).toHaveLength(1);
    expect(entry.cleared[0].note).toMatch(/use fd, not find/);
    // A squawk run does not touch the ratings.
    expect(checkride.overview().ratings.overall).toBeNull();
  });

  test('a reply flagged by hand joins the list; a dismissed squawk leaves it', async () => {
    await checkride.build();
    const flagged = await checkride.flagSquawk({ session: 'web:general', match: 'One file changed.', note: 'Show the diff too' });
    expect(flagged).toMatchObject({ origin: 'flagged', note: 'Show the diff too' });
    expect(checkride.listSquawks().map(s => s.origin).sort()).toEqual(['detected', 'flagged']);

    // A flag survives a rebuild.
    await checkride.build();
    expect(checkride.listSquawks()).toHaveLength(2);

    checkride.dismissSquawk(flagged.id);
    const detected = checkride.listSquawks()[0];
    checkride.dismissSquawk(detected.id);
    expect(checkride.listSquawks()).toHaveLength(0);
    // A dismissed correction does not come back when history is read again.
    await checkride.build();
    expect(checkride.listSquawks()).toHaveLength(0);
    await expect(checkride.start({ mode: 'squawks' })).rejects.toMatchObject({ status: 400 });
  });

  test('a flag on a session that is gone is kept as a note', async () => {
    const flagged = await checkride.flagSquawk({ session: 'web:missing', match: 'x', note: 'remember this' });
    expect(flagged).toMatchObject({ status: 'untestable', note: 'remember this' });
    await expect(checkride.flagSquawk({})).rejects.toMatchObject({ status: 400 });
  });
});

describe('ratings in use', () => {
  const bash = { command: 'rm -rf build' };

  test('asking first is off unless the owner turns it on', async () => {
    expect(checkride.askFirst('bash', bash)).toBeNull();
  });

  test('with it on, an unrated kind of work asks, a rated one does not', async () => {
    checkride.setConfig({ ask_first: { enabled: true, below: 60 }, quick_sample: 20 });
    const before = checkride.askFirst('bash', bash);
    expect(before.reason).toMatch(/no checkride rating for shell work yet/);
    expect(before.summary).toBe('run `rm -rf build`');
    expect(checkride.askFirst('read_file', { path: 'a' })).toBeNull(); // looking is never asked about

    await runAndWait({ mode: 'quick' });
    // Rated for code and files; shell work has no cases, so it still asks.
    expect(checkride.askFirst('bash', { command: 'git push' })).toBeNull();
    expect(checkride.askFirst('file_write', { path: 'notes.txt', content: 'x' })).toBeNull();
    expect(checkride.askFirst('bash', bash)).not.toBeNull();
  });

  test('a low rating asks, and says the number', async () => {
    checkride.setConfig({ ask_first: { enabled: true, below: 60 }, quick_sample: 20 });
    model = (text) => (/status of repo/.test(text) ? { response: 'clean', toolCalls: null } : goodModel(text));
    await runAndWait({ mode: 'quick' });
    expect(checkride.askFirst('bash', { command: 'git push' }).reason).toMatch(/rated 0 of 100 for code work/);
    expect(checkride.ratingFor('code')).toMatchObject({ score: 0, level: 'low', label: 'Code' });
    expect(checkride.ratingFor('calendar')).toMatchObject({ score: null, level: 'unrated' });
  });

  test('hand-off is suggested only when turned on and the rating is measured low', async () => {
    checkride.setConfig({ quick_sample: 20 });
    model = (text) => (/status of repo/.test(text) ? { response: 'clean', toolCalls: null } : goodModel(text));
    await runAndWait({ mode: 'quick' });
    expect(checkride.handOff('code')).toBeNull();
    checkride.setConfig({ hand_off: { enabled: true, below: 50 } });
    expect(checkride.handOff('code')).toMatchObject({ kind: 'code', score: 0 });
    expect(checkride.handOff('file_ops')).toBeNull(); // rated well
    expect(checkride.handOff('calendar')).toBeNull(); // never measured
  });
});

describe('the logbook', () => {
  test('records each run with the change since the last one', async () => {
    checkride.setConfig({ quick_sample: 20 });
    model = (text) => (/status of repo/.test(text) ? { response: 'clean', toolCalls: null } : goodModel(text));
    await runAndWait({ mode: 'quick' });
    const first = checkride.logbook().entries[0];
    expect(first).toMatchObject({ mode: 'quick', previous: null, change: null, seen: false, scored: 9 });
    expect(first.kinds.find(k => k.kind === 'code')).toMatchObject({ previous: null, n: 4 });

    model = goodModel;
    now += 3600000;
    await runAndWait({ mode: 'quick' });
    const [second] = checkride.logbook().entries;
    expect(second.previous).toBe(first.overall);
    expect(second.overall).toBeGreaterThan(first.overall);
    expect(second.kinds.find(k => k.kind === 'code').previous).toBe(first.kinds.find(k => k.kind === 'code').score);
    // The change is measured on the cases flown both times.
    expect(second).toMatchObject({ change: second.overall - first.overall, changeOn: 9, changeClear: true });
    expect(second.kinds.find(k => k.kind === 'code')).toMatchObject({ changeClear: true });
    expect(second.kinds.find(k => k.kind === 'code').change).toBeGreaterThan(80);
    expect(second.kinds.find(k => k.kind === 'file_ops')).toMatchObject({ change: 0, changeClear: false });
    expect(checkride.overview().ratings.history).toHaveLength(2);

    checkride.markLogbookSeen();
    expect(checkride.logbook().entries.every(e => e.seen)).toBe(true);
  });

  test('a change is called clear only when it is more than run-to-run noise', () => {
    const pairs = (list) => list.map(([before, after]) => ({ before, after }));
    // Too few cases to say anything.
    expect(checkride.changeOf(pairs([[0, 1], [0, 1]]))).toEqual({ change: null, changeClear: false });
    // One case of eight flipped: a number, but not a finding.
    expect(checkride.changeOf(pairs([[1, 0], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1], [0, 0], [0, 0]]))).toEqual({ change: -12, changeClear: false });
    // Most cases moved the same way.
    expect(checkride.changeOf(pairs([[0, 1], [0, 1], [0.2, 0.9], [0, 1], [1, 1], [0.1, 0.8]]))).toMatchObject({ changeClear: true });
    expect(checkride.changeOf(pairs([[1, 1], [0.5, 0.5], [0, 0]]))).toEqual({ change: 0, changeClear: false });
  });
});

describe('the nightly run', () => {
  const at = (hour) => { const d = new Date(); d.setHours(hour, 10, 0, 0); return d.getTime(); };

  test('starts once, at the chosen hour, when the owner is not mid-turn', async () => {
    checkride._tick();
    expect(checkride.status().active).toBe(false); // off by default

    checkride.setConfig({ nightly: { enabled: true, hour: 2 } });
    now = at(14);
    checkride._tick();
    expect(checkride._state.run).toBeNull(); // wrong hour

    now = at(2);
    userActive = true;
    checkride._tick();
    expect(checkride._state.run).toBeNull(); // the owner is using the model

    userActive = false;
    checkride._tick();
    await new Promise(r => setTimeout(r, 50));
    await checkride._state.run.promise;
    expect(checkride.status()).toMatchObject({ phase: 'complete', mode: 'full' });
    expect(checkride.logbook().entries[0].nightly).toBe(true);

    const runId = checkride._state.run.id;
    checkride._tick();
    expect(checkride._state.run.id).toBe(runId); // not twice in one night
  });
});
