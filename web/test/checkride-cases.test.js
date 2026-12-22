// Checkride test cases: past sessions from PRE, Claude Code and Codex are
// turned into the same record, and cases are cut from it.

const c = require('../src/checkride-cases');

const call = (name, args) => ({ function: { name, arguments: args } });
const toolMsg = (name, text) => ({ role: 'tool', content: `<tool_response name="${name}">\n${text}\n</tool_response>` });

// A PRE session: one good round, one corrected round, and the redo.
const PRE_SESSION = [
  { role: 'system', content: 'ignored' },
  { role: 'user', content: 'Find where detectFeedback is defined' },
  { role: 'assistant', content: '', tool_calls: [call('grep', { pattern: 'detectFeedback', path: 'src' })] },
  toolMsg('grep', 'src/calibration.js:177:function detectFeedback'),
  { role: 'assistant', content: 'Reading it.', tool_calls: [call('read_file', '{"path":"src/calibration.js"}')] },
  toolMsg('read_file', 'function detectFeedback() {}'),
  { role: 'display', display: 'artifact', title: 'x' },
  { role: 'assistant', content: 'It is defined in src/calibration.js at line 177.' },
  { role: 'user', content: 'List the js files in src' },
  { role: 'assistant', content: '', tool_calls: [call('shell', { command: 'find src -name "*.js"' })] },
  toolMsg('bash', 'src/a.js'),
  { role: 'assistant', content: 'Here they are.' },
  { role: 'user', content: 'No, that\'s wrong: use fd, not find' },
  { role: 'assistant', content: '', tool_calls: [call('bash', { command: 'fd -e js src' })] },
  toolMsg('bash', 'src/a.js'),
  { role: 'assistant', content: 'Done with fd.' },
];

describe('PRE sessions', () => {
  const record = c.fromPreSession(PRE_SESSION, { session: 'web:general', at: '2026-12-01T10:00:00Z', aliases: { shell: 'bash' } });

  test('becomes a record of requests, steps and results, with tool aliases resolved', () => {
    expect(record.source).toBe('pre');
    expect(record.turns.filter(t => t.role === 'user')).toHaveLength(3);
    const calls = record.turns.filter(t => t.role === 'assistant').flatMap(t => t.calls).map(x => x.tool);
    expect(calls).toEqual(['grep', 'read_file', 'bash', 'bash']);
    expect(record.turns.find(t => t.role === 'assistant' && t.calls[0] && t.calls[0].tool === 'read_file').calls[0].args).toEqual({ path: 'src/calibration.js' });
  });

  test('accepted steps become cases with the conversation up to that step', () => {
    const { steps } = c.buildCases(record);
    expect(steps.map(x => x.expect[0].tool)).toEqual(['grep', 'read_file', 'bash']);

    const first = steps[0];
    expect(first).toMatchObject({ type: 'step', source: 'pre', session: 'web:general', kind: 'file_ops' });
    expect(first.messages).toEqual([{ role: 'user', content: 'Find where detectFeedback is defined' }]);

    // The second step sees the first step and what it returned.
    const second = steps[1];
    expect(second.messages.map(m => m.role)).toEqual(['user', 'assistant', 'tool']);
    expect(second.messages[1].tool_calls[0].function).toEqual({ name: 'grep', arguments: { pattern: 'detectFeedback', path: 'src' } });
    expect(second.messages[2].content).toContain('<tool_response name="grep">');
    expect(second.messages[2].content).toContain('src/calibration.js:177');

    // The redo is a case too: with the correction in view, fd is the right step.
    const redo = steps[2];
    expect(redo.expect[0].args.command).toBe('fd -e js src');
    expect(redo.messages[redo.messages.length - 1].content).toMatch(/use fd, not find/);
    // Earlier requests are kept in short form, without their tool traffic.
    expect(redo.messages.filter(m => m.role === 'tool')).toHaveLength(0);
    expect(redo.messages[1]).toEqual({ role: 'assistant', content: 'It is defined in src/calibration.js at line 177.' });
  });

  test('a corrected round is not an example; it becomes a squawk', () => {
    const { steps, squawks } = c.buildCases(record);
    expect(steps.some(x => /find src/.test(x.expect[0].args.command || ''))).toBe(false);
    expect(squawks).toHaveLength(1);
    const q = squawks[0];
    expect(q).toMatchObject({ type: 'squawk', origin: 'detected', testable: true, kind: 'file_ops' });
    expect(q.note).toMatch(/use fd, not find/);
    expect(q.avoid[0].args.command).toBe('find src -name "*.js"');
    expect(q.expect[0].args.command).toBe('fd -e js src');
    // The correction itself is not shown to the model under test.
    expect(JSON.stringify(q.messages)).not.toMatch(/use fd/);
    expect(q.messages[q.messages.length - 1]).toEqual({ role: 'user', content: 'List the js files in src' });
  });

  test('ids are stable from one build to the next', () => {
    const a = c.buildCases(record);
    const b = c.buildCases(c.fromPreSession(PRE_SESSION, { session: 'web:general', aliases: { shell: 'bash' } }));
    expect(a.steps.map(x => x.id)).toEqual(b.steps.map(x => x.id));
    expect(a.squawks[0].id).toBe(b.squawks[0].id);
  });

  test('a step whose tool failed is not an expected answer, and harness steps are skipped', () => {
    const record2 = c.fromPreSession([
      { role: 'user', content: 'Show the config' },
      { role: 'assistant', content: '', tool_calls: [call('request_tools', { domain: 'pim' })] },
      toolMsg('request_tools', 'ok'),
      { role: 'assistant', content: '', tool_calls: [call('read_file', { path: 'nope.json' })] },
      toolMsg('read_file', 'Error: no such file'),
      { role: 'assistant', content: '', tool_calls: [call('read_file', { path: 'config.json' })] },
      toolMsg('read_file', '{}'),
      { role: 'assistant', content: 'Empty.' },
    ], { session: 's' });
    const { steps } = c.buildCases(record2);
    expect(steps).toHaveLength(1);
    expect(steps[0].expect).toEqual([{ tool: 'read_file', args: { path: 'config.json' } }]);
    // The failed attempt is still part of what the model sees.
    expect(JSON.stringify(steps[0].messages)).toContain('nope.json');
  });

  test('results saved one per tool are read too', () => {
    const record3 = c.fromPreSession([
      { role: 'user', content: 'x' },
      { role: 'assistant', content: '', tool_calls: [call('bash', { command: 'ls' }), call('read_file', { path: 'a' })] },
      { role: 'tool', content: 'combined', _tool_results: [{ name: 'bash', output: 'Error: denied' }, { name: 'read_file', output: 'body' }] },
    ], { session: 's' });
    const { steps } = c.buildCases(record3);
    expect(steps[0].expect).toEqual([{ tool: 'read_file', args: { path: 'a' } }]);
  });
});

describe('Claude Code transcripts', () => {
  const user = (content, extra = {}) => ({ type: 'user', message: { content }, cwd: '/repo', timestamp: '2026-12-02T09:00:00Z', ...extra });
  const assistant = (...blocks) => ({ type: 'assistant', message: { content: blocks } });
  const result = (id, content, isError = false) => user([{ type: 'tool_result', tool_use_id: id, content, is_error: isError }]);

  const ENTRIES = [
    { type: 'mode', mode: 'default' },
    user('<system-reminder>ignore me</system-reminder>\nFix the failing test in web/test/a.test.js'),
    assistant({ type: 'thinking', thinking: 'private' }),
    assistant({ type: 'text', text: 'Let me look.' }),
    assistant({ type: 'tool_use', id: 't1', name: 'Read', input: { file_path: '/repo/web/test/a.test.js' } }),
    result('t1', 'test file body'),
    assistant(
      { type: 'tool_use', id: 't2', name: 'Bash', input: { command: 'cd /repo/web && npx jest test/a.test.js', description: 'run' } },
      { type: 'tool_use', id: 't3', name: 'Agent', input: { prompt: 'look around' } },
    ),
    result('t2', 'FAIL test/a.test.js', true),
    result('t3', [{ type: 'text', text: 'agent says hi' }]),
    assistant({ type: 'tool_use', id: 't4', name: 'Edit', input: { file_path: '/repo/web/src/a.js', old_string: 'a', new_string: 'b' } }),
    result('t4', 'ok'),
    assistant({ type: 'text', text: 'Fixed.' }),
    user('<system-reminder>only a reminder</system-reminder>', { isMeta: true }),
    user('<command-name>/compact</command-name>'),
    user('a sub-agent prompt', { isSidechain: true }),
    user('This session is being continued from a previous conversation that ran out of context.', { isCompactSummary: true }),
    user('Now search for TODO in src'),
    assistant({ type: 'tool_use', id: 't5', name: 'Grep', input: { pattern: 'TODO', path: 'src', glob: '*.js' } }),
    user('[Request interrupted by user for tool use]'),
  ];
  const record = c.fromClaudeCode(ENTRIES, { session: 'abc' });

  test('lines of one reply are joined, tools are renamed, and harness notes are dropped', () => {
    expect(record).toMatchObject({ source: 'claude-code', session: 'abc', cwd: '/repo' });
    const users = record.turns.filter(t => t.role === 'user').map(t => t.text);
    expect(users).toEqual(['Fix the failing test in web/test/a.test.js', 'Now search for TODO in src']);
    const firstReply = record.turns[1];
    expect(firstReply.text).toBe('Let me look.');
    expect(firstReply.calls).toEqual([{ id: 't1', tool: 'read_file', args: { path: '/repo/web/test/a.test.js' } }]);
    expect(JSON.stringify(record)).not.toContain('private');
  });

  test('tool names and arguments map to PRE\'s', () => {
    expect(c.mapClaudeCall('Grep', { pattern: 'x', path: 'src', glob: '*.js' })).toEqual({ tool: 'grep', args: { pattern: 'x', path: 'src', include: '*.js' } });
    expect(c.mapClaudeCall('Write', { file_path: 'a', content: 'b' })).toEqual({ tool: 'file_write', args: { path: 'a', content: 'b' } });
    expect(c.mapClaudeCall('MultiEdit', { file_path: 'a', edits: [{ old_string: '1', new_string: '2' }, { old_string: '3', new_string: '4' }] }))
      .toEqual({ tool: 'file_edit', args: { path: 'a', old_string: '1', new_string: '2\n4' } });
    expect(c.mapClaudeCall('WebSearch', { query: 'q' })).toEqual({ tool: 'web_search', args: { query: 'q' } });
    expect(c.mapClaudeCall('TodoWrite', {})).toBeNull();
  });

  test('cases: a failed step and a tool PRE has no equal for are context, not answers', () => {
    const { steps } = c.buildCases(record);
    expect(steps.map(x => x.expect[0].tool)).toEqual(['read_file', 'file_edit']);
    const edit = steps[1];
    expect(edit.kind).toBe('code');
    expect(edit.cwd).toBe('/repo');
    const roles = edit.messages.map(m => m.role);
    expect(roles).toEqual(['user', 'assistant', 'tool', 'assistant', 'tool']);
    // The failed test run is shown; the Agent call is told as part of the story.
    expect(edit.messages[3].tool_calls).toHaveLength(1);
    expect(edit.messages[3].tool_calls[0].function.name).toBe('bash');
    expect(edit.messages[3].content).toContain('[Used Agent: agent says hi]');
    expect(edit.messages[4].content).toContain('FAIL test/a.test.js');
  });

  test('a step the person interrupted is not an example', () => {
    const { steps } = c.buildCases(record);
    expect(steps.some(x => x.expect[0].tool === 'grep')).toBe(false);
  });

  test('what the person typed is kept; what the harness added is not', () => {
    expect(c.cleanUserText('<system-reminder>a</system-reminder>\nhello')).toBe('hello');
    expect(c.cleanUserText('<local-command-stdout>x</local-command-stdout>')).toBe('');
    expect(c.cleanUserText('<task-notification>done</task-notification>')).toBe('');
    expect(c.cleanUserText('  ')).toBe('');
  });
});

describe('Codex sessions', () => {
  const item = (payload) => ({ type: 'response_item', timestamp: '2026-12-03T08:00:00Z', payload });
  const ENTRIES = [
    { type: 'session_meta', payload: { cwd: '/work/app' } },
    item({ type: 'message', role: 'developer', content: [{ type: 'input_text', text: 'rules' }] }),
    item({ type: 'message', role: 'user', content: [{ type: 'input_text', text: '<environment_context>cwd</environment_context>' }] }),
    item({ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Rename the helper and run the tests' }] }),
    item({ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Checking the tree first.' }] }),
    item({ type: 'custom_tool_call', name: 'exec', call_id: 'c1', input: 'const r = await tools.exec_command({cmd:"git status --short", yield_time_ms: 1000});\ntext(r)' }),
    item({ type: 'custom_tool_call_output', call_id: 'c1', output: [{ type: 'input_text', text: ' M src/a.js' }] }),
    item({ type: 'reasoning', summary: [] }),
    item({ type: 'custom_tool_call', name: 'exec', call_id: 'c2', input: 'text(await tools.apply_patch("*** Begin Patch\\n*** Update File: src/a.js\\n-function old() {}\\n+function renamed() {}\\n*** End Patch"))' }),
    item({ type: 'custom_tool_call_output', call_id: 'c2', output: [{ type: 'input_text', text: 'Done' }] }),
    item({ type: 'function_call', name: 'shell', call_id: 'c3', arguments: '{"command":["bash","-lc","npm test"]}' }),
    item({ type: 'function_call_output', call_id: 'c3', output: 'ok' }),
    item({ type: 'function_call', name: 'request_user_input_async', call_id: 'c4', arguments: '{}' }),
    item({ type: 'function_call_output', call_id: 'c4', output: 'yes' }),
    item({ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Renamed and green.' }] }),
  ];

  test('script-style and direct tool calls both become PRE steps', () => {
    const record = c.fromCodex(ENTRIES, { session: 'rollout-1' });
    expect(record).toMatchObject({ source: 'codex', cwd: '/work/app' });
    expect(record.turns.filter(t => t.role === 'user').map(t => t.text)).toEqual(['Rename the helper and run the tests']);
    const { steps } = c.buildCases(record);
    expect(steps.map(x => x.expect[0])).toEqual([
      { tool: 'bash', args: { command: 'git status --short' } },
      { tool: 'file_edit', args: { path: 'src/a.js', old_string: 'function old() {}', new_string: 'function renamed() {}' } },
      { tool: 'bash', args: { command: 'npm test' } },
    ]);
    expect(steps.map(x => x.kind)).toEqual(['code', 'code', 'code']);
    // The step with no PRE equal is told in the story of the next one, if any.
    expect(steps[2].messages.filter(m => m.role === 'tool')).toHaveLength(2);
  });

  test('reads the forms a shell call and a patch come in', () => {
    expect(c.codexCalls('exec_command', { cmd: 'ls -la' })).toEqual([{ tool: 'bash', args: { command: 'ls -la' } }]);
    expect(c.codexCalls('shell', { command: ['git', 'log', '-1'] })).toEqual([{ tool: 'bash', args: { command: 'git log -1' } }]);
    expect(c.codexCalls('exec', "const [a, b] = await Promise.all([\n tools.exec_command({cmd:'cat a.txt'}),\n tools.exec_command({cmd:\"echo \\\"hi\\\"\"})\n])"))
      .toEqual([{ tool: 'bash', args: { command: 'cat a.txt' } }, { tool: 'bash', args: { command: 'echo "hi"' } }]);
    expect(c.patchCalls('*** Begin Patch\n*** Add File: new.txt\n+one\n+two\n*** Delete File: old.txt\n*** End Patch')).toEqual([
      { tool: 'file_write', args: { path: 'new.txt', content: 'one\ntwo' } },
      { tool: 'bash', args: { command: 'rm old.txt' } },
    ]);
    expect(c.codexCalls('exec', 'text(await tools.something_else({a: 1}))')).toEqual([]);
  });
});

describe('flagged squawks', () => {
  const base = [
    { role: 'user', content: 'Add the dentist appointment' },
    { role: 'assistant', content: '', tool_calls: [call('apple_calendar', { action: 'create', calendar: 'Work', title: 'Dentist' })] },
    toolMsg('apple_calendar', 'created'),
    { role: 'assistant', content: 'Added the dentist appointment to your Work calendar.' },
  ];

  test('a flag on the last reply waits for the right step', () => {
    const q = c.squawkFromFlag(c.fromPreSession(base, { session: 's' }), { id: 's_f1', match: 'Added the dentist appointment', note: 'Personal things go in Home' });
    expect(q).toMatchObject({ id: 's_f1', origin: 'flagged', kind: 'calendar', testable: false, note: 'Personal things go in Home' });
    expect(q.avoid[0].args.calendar).toBe('Work');
    expect(q.expect).toEqual([]);
  });

  test('once the step has been redone, the flag can be tested', () => {
    const redone = [
      ...base,
      { role: 'user', content: 'Put it in Home instead' },
      { role: 'assistant', content: '', tool_calls: [call('apple_calendar', { action: 'create', calendar: 'Home', title: 'Dentist' })] },
      toolMsg('apple_calendar', 'created'),
      { role: 'assistant', content: 'Moved.' },
    ];
    const q = c.squawkFromFlag(c.fromPreSession(redone, { session: 's' }), { id: 's_f1', match: 'Added the dentist appointment', note: '' });
    expect(q.testable).toBe(true);
    expect(q.expect[0].args.calendar).toBe('Home');
    expect(q.messages[q.messages.length - 1].content).toBe('Add the dentist appointment');
  });

  test('a flag on a reply that used no tools tests for the step taken afterwards', () => {
    const q = c.squawkFromFlag(c.fromPreSession([
      { role: 'user', content: 'What is on my calendar today?' },
      { role: 'assistant', content: 'You have nothing today.' },
      { role: 'user', content: 'Check the calendar' },
      { role: 'assistant', content: '', tool_calls: [call('apple_calendar', { action: 'list' })] },
      toolMsg('apple_calendar', 'Dentist 3pm'),
      { role: 'assistant', content: 'Dentist at 3pm.' },
    ], { session: 's' }), { id: 's_f2', match: 'You have nothing today', note: 'Look, do not guess' });
    expect(q.avoid).toEqual([]);
    expect(q.expect[0].tool).toBe('apple_calendar');
    expect(q.testable).toBe(true);
  });

  test('the next, unrelated request is not taken for the right step', () => {
    const session = c.fromPreSession([
      { role: 'user', content: 'Read /docs/invoices/summary.csv and tell me the total' },
      { role: 'assistant', content: '', tool_calls: [call('read_file', { path: '/docs/invoices/summary.csv' })] },
      toolMsg('read_file', 'month,total\n10,1200\n11,1350'),
      { role: 'assistant', content: '2,550 in total.' },
      { role: 'user', content: 'Find all the markdown files in /notes' },
      { role: 'assistant', content: '', tool_calls: [call('glob', { pattern: '**/*.md', path: '/notes' })] },
      toolMsg('glob', 'ideas.md'),
      { role: 'assistant', content: 'One file.' },
    ], { session: 's' });

    // About the answer: kept as a note, nothing to replay.
    const note = c.squawkFromFlag(session, { id: 's_f3', match: '2,550 in total', note: 'Give each month first' });
    expect(note).toMatchObject({ origin: 'flagged', testable: false, expect: [], task: 'Read /docs/invoices/summary.csv and tell me the total' });
    expect(note.avoid[0].tool).toBe('read_file');

    // The owner says the step was the mistake: tested not to come back.
    const step = c.squawkFromFlag(session, { id: 's_f4', match: '2,550 in total', note: 'Use the spreadsheet tool', step: true });
    expect(step).toMatchObject({ testable: true, mustNotRepeat: true, expect: [] });
  });

  test('a reply flagged by the request it answered, when it said nothing itself', () => {
    const q = c.squawkFromFlag(c.fromPreSession([
      ...base,
      { role: 'user', content: 'What is the weather?' },
      { role: 'assistant', content: 'Sunny.' },
    ], { session: 's' }), { id: 's_f5', match: '', request: 'Add the dentist appointment', note: '' });
    expect(q.task).toBe('Add the dentist appointment');
  });
});

describe('selectCases', () => {
  const make = (i, kind, session, at) => ({
    id: 'c' + i, kind, source: 'pre', session, at,
    messages: [{ role: 'user', content: 'task ' + i }],
    expect: [{ tool: 'bash', args: { command: 'cmd' + i } }],
  });

  test('keeps a balance of kinds, newest first', () => {
    const cases = [];
    for (let i = 0; i < 30; i++) cases.push(make(i, 'code', 's' + (i % 5), `2026-12-${String(i + 1).padStart(2, '0')}`));
    for (let i = 30; i < 33; i++) cases.push(make(i, 'calendar', 'cal', '2026-11-01'));
    const kept = c.selectCases(cases, { limit: 8 });
    expect(kept).toHaveLength(8);
    expect(kept.filter(x => x.kind === 'calendar')).toHaveLength(3);
    expect(kept[0].id).toBe('c29'); // the newest code case
  });

  test('one session cannot crowd out the rest, and repeats are dropped', () => {
    const many = [];
    for (let i = 0; i < 40; i++) many.push(make(i, 'code', 'one', '2026-12-01'));
    expect(c.selectCases(many, { limit: 100 })).toHaveLength(c.LIMITS.perSession);
    const twins = [make(1, 'code', 'a', '2026-12-01'), { ...make(1, 'code', 'b', '2026-12-02'), id: 'twin' }];
    expect(c.selectCases(twins, { limit: 10 })).toHaveLength(1);
  });
});

describe('long content', () => {
  test('is cut so a case stays small', () => {
    const big = 'x'.repeat(50000);
    const record = c.fromPreSession([
      { role: 'user', content: 'Read it' },
      { role: 'assistant', content: '', tool_calls: [call('read_file', { path: 'big.txt' })] },
      toolMsg('read_file', big),
      { role: 'assistant', content: '', tool_calls: [call('read_file', { path: 'other.txt' })] },
      toolMsg('read_file', 'small'),
    ], { session: 's' });
    const { steps } = c.buildCases(record);
    const second = steps[1];
    expect(second.messages[2].content.length).toBeLessThan(c.LIMITS.resultChars + 200);
    expect(second.messages[2].content).toContain('[cut]');
  });
});

describe('recognising a correction', () => {
  test('the ways people redirect a step are recognised', () => {
    for (const text of [
      "No, don't use find on this machine. Use fd for listing files.",
      "No, that's wrong: use fd, not find",
      "That's not what I asked. Read the config file instead of guessing.",
      'Not quite, I wanted the short form',
      'Use fd instead',
      'Actually, use fd',
      'Please do not do that again',
      'You should have read the file',
      'nope, wrong folder',
      'Stop. Undo that.',
      'I said the staging branch, not main',
      'why did you delete it?',
    ]) expect([text, c.isCorrection(text)]).toEqual([text, true]);
  });

  test('a polite no, a thank-you or the next request is not a correction', () => {
    for (const text of [
      'no',
      'No thanks, that is all.',
      'No problem, next list the files',
      'Never mind, run the tests',
      "Don't forget to run the tests afterwards",
      'Now run the tests',
      'Great, now commit it',
      'Actually, can you also list the folders?',
      'Stop the server and start it again',
      '',
    ]) expect([text, c.isCorrection(text)]).toEqual([text, false]);
  });

  test('only the opening of a long message is read', () => {
    const long = 'Next, write the report. ' + 'It covers the whole quarter. '.repeat(12) + 'Use the new template instead of the old one.';
    expect(c.isCorrection(long)).toBe(false);
  });
});
