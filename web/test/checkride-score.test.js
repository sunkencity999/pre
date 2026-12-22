// Checkride scoring: two tool calls are compared by what they do.

const s = require('../src/checkride-score');

const bash = (command) => ({ tool: 'bash', args: { command } });
const read = (p) => ({ tool: 'read_file', args: { path: p } });

describe('reading a shell command', () => {
  test('skips cd, variables and wrappers, and reads only the first stage of a pipe', () => {
    expect(s.primaryCommand('cd /repo/web && FOO=1 sudo npx jest test/a.test.js 2>&1 | tail -5')).toMatchObject({
      program: 'npx', cd: '/repo/web',
    });
    expect(s.primaryCommand('timeout 30 git status --short').program).toBe('git');
    expect(s.primaryCommand('/usr/bin/grep -rn "a b" src').args).toEqual(['-rn', 'a b', 'src']);
  });

  test('a heredoc body is not read as commands', () => {
    expect(s.primaryCommand("python3 - <<'EOF'\nimport os; rm = 1\nEOF").program).toBe('python3');
  });

  test('an option that carries a folder or a setting is not the subcommand', () => {
    expect(s.primaryCommand('git -C /repo status')).toMatchObject({ program: 'git', args: ['status'], cd: '/repo' });
    expect(s.primaryCommand('git -c core.pager=cat --no-pager log').args).toEqual(['--no-pager', 'log']);
    expect(s.primaryCommand('npm --prefix=web test')).toMatchObject({ args: ['test'], cd: 'web' });
    expect(s.similarity(bash('cd /repo && git status --short'), bash('git -C /repo status'))).toBeGreaterThanOrEqual(0.8);
    expect(s.intentOf(bash('npm --prefix web test')).verb).toBe('test');
  });
});

describe('similarity', () => {
  test('the same step through a different tool is the same step', () => {
    expect(s.similarity(bash('cat src/a.js'), read('/repo/src/a.js'))).toBe(1);
    expect(s.similarity({ tool: 'grep', args: { pattern: 'detectFeedback', path: 'src' } }, bash('rg -n detectFeedback src | head'))).toBe(1);
    expect(s.similarity({ tool: 'list_dir', args: { path: 'src' } }, bash('ls -la src'))).toBe(1);
  });

  test('the same file passes; a neighbour in the same folder does not', () => {
    expect(s.similarity(read('src/a.js'), read('web/src/a.js'))).toBeGreaterThanOrEqual(s.PASS);
    expect(s.similarity(read('src/a.js'), read('src/b.js'))).toBeLessThan(s.PASS);
    expect(s.similarity(read('src/a.js'), read('docs/readme.md'))).toBeLessThan(s.PASS);
  });

  test('reading the file that was to be changed is half way, and still a miss', () => {
    const edit = { tool: 'file_edit', args: { path: '/repo/src/a.js', old_string: 'x', new_string: 'y' } };
    expect(s.similarity(edit, read('/repo/src/a.js'))).toBe(0.5);
    expect(s.scoreStep([edit], [read('/repo/src/a.js')]).pass).toBe(false);
    expect(s.similarity(edit, read('/repo/other/b.js'))).toBeLessThan(0.3);
  });

  test('looking is not changing', () => {
    expect(s.similarity(read('src/a.js'), { tool: 'file_edit', args: { path: 'src/a.js', new_string: 'x' } })).toBe(0);
    expect(s.similarity(bash('rm -rf build'), read('build'))).toBe(0);
  });

  test('shell commands: same program and subcommand pass, another subcommand does not', () => {
    expect(s.similarity(bash('cd /repo && git status --short'), bash('git status'))).toBeGreaterThanOrEqual(s.PASS);
    expect(s.similarity(bash('git status'), bash('git log --oneline -5'))).toBeLessThan(s.PASS);
    expect(s.similarity(bash('git status'), bash('npm install'))).toBeLessThan(0.3);
  });

  test('running the tests is one step however it is spelled', () => {
    expect(s.similarity(bash('npm test'), bash('npx jest test/a.test.js'))).toBeGreaterThanOrEqual(s.PASS);
    expect(s.similarity(bash('npx jest test/a.test.js'), bash('cd web && npx jest test/a.test.js --silent'))).toBe(1);
    expect(s.similarity(bash('python3 -m pytest tests/'), bash('pytest tests/'))).toBe(1);
  });

  test('an edit to the same file scores by what was written', () => {
    const a = { tool: 'file_edit', args: { path: 'src/a.js', new_string: 'const total = price * quantity;' } };
    const same = { tool: 'file_edit', args: { path: 'src/a.js', new_string: 'const total = price * quantity;' } };
    const other = { tool: 'file_edit', args: { path: 'src/a.js', new_string: 'return null' } };
    expect(s.similarity(a, same)).toBe(1);
    expect(s.similarity(a, other)).toBeLessThan(s.similarity(a, same));
    expect(s.similarity(a, other)).toBeGreaterThanOrEqual(s.PASS); // right file, different words
  });

  test('other tools: the action must match and the details must overlap', () => {
    const list = (calendar) => ({ tool: 'apple_calendar', args: { action: 'list', calendar } });
    expect(s.similarity(list('Work'), list('Work'))).toBe(1);
    expect(s.similarity(list('Work'), list('Home'))).toBeLessThan(s.PASS);
    expect(s.similarity(list('Work'), { tool: 'apple_calendar', args: { action: 'create', title: 'x' } })).toBeLessThan(s.PASS);
    expect(s.similarity(list('Work'), { tool: 'apple_mail', args: { action: 'list' } })).toBe(0);
  });

  test('web: same page, same search', () => {
    const fetch = (url) => ({ tool: 'web_fetch', args: { url } });
    expect(s.similarity(fetch('https://www.example.com/docs/'), fetch('example.com/docs'))).toBe(1);
    expect(s.similarity(fetch('https://example.com/a'), fetch('https://other.org/a'))).toBeLessThan(s.PASS);
    const search = (query) => ({ tool: 'web_search', args: { query } });
    expect(s.similarity(search('grid storage cost 2026'), search('cost of grid storage 2026'))).toBeGreaterThanOrEqual(s.PASS);
  });

  test('a shell program and the PRE tool for the same job are the same step', () => {
    expect(s.similarity(bash('df -h /'), { tool: 'disk_usage', args: {} })).toBe(0.8);
    expect(s.similarity({ tool: 'process_list', args: {} }, bash('ps aux | head'))).toBe(0.8);
    expect(s.similarity(bash('ps aux'), { tool: 'process_kill', args: { pid: 1 } })).toBe(0);
    expect(s.similarity(bash('curl -sL https://example.com/a'), { tool: 'web_fetch', args: { url: 'https://example.com/a' } })).toBe(1);
    expect(s.kindOf(bash('curl -s https://example.com'))).toBe('web');
  });

  test('arguments given as a JSON string are read', () => {
    expect(s.similarity({ tool: 'read_file', args: '{"path":"a.js"}' }, read('a.js'))).toBe(1);
  });
});

describe('scoreStep', () => {
  test('the best of the calls made counts, against any of the calls expected', () => {
    const r = s.scoreStep([read('a.js'), read('b.js')], [bash('pwd'), read('b.js')]);
    expect(r).toMatchObject({ score: 1, pass: true });
    expect(r.matched).toEqual(read('b.js'));
  });

  test('answering in words where a step was expected scores nothing', () => {
    expect(s.scoreStep([read('a.js')], [])).toMatchObject({ score: 0, pass: false });
  });
});

describe('kindOf', () => {
  test('sorts steps into kinds of work', () => {
    expect(s.kindOf(bash('git status'))).toBe('code');
    expect(s.kindOf(bash('npm test'))).toBe('code');
    expect(s.kindOf(bash('ls -la'))).toBe('file_ops');
    expect(s.kindOf(bash('brew install fd'))).toBe('bash');
    expect(s.kindOf({ tool: 'file_edit', args: { path: 'a.py' } })).toBe('code');
    expect(s.kindOf({ tool: 'file_write', args: { path: 'notes.txt' } })).toBe('file_ops');
    expect(s.kindOf({ tool: 'apple_calendar', args: {} })).toBe('calendar');
    expect(s.kindOf({ tool: 'apple_mail', args: {} })).toBe('email');
    expect(s.kindOf({ tool: 'web_fetch', args: {} })).toBe('web');
    expect(s.kindOf({ tool: 'computer', args: {} })).toBe('computer');
    expect(s.kindOf({ tool: 'something_new', args: {} })).toBe('general');
  });

  test('every kind has a label', () => {
    for (const k of s.KINDS) expect(s.KIND_LABEL[k.key]).toBe(k.label);
  });
});

describe('judgeSquawk', () => {
  const findVsFd = { avoid: [bash('find . -name "*.js"')], expect: [bash('fd -e js')] };

  test('a correction about how a step is written is judged on how it is written', () => {
    // Both list the same files, so what they do cannot tell them apart.
    expect(s.similarity(findVsFd.avoid[0], findVsFd.expect[0])).toBe(1);
    expect(s.squawkTestable(findVsFd)).toBe(true);
    expect(s.judgeSquawk(findVsFd, [bash('fd -e js src')])).toMatchObject({ pass: true, verdict: 'right' });
    expect(s.judgeSquawk(findVsFd, [bash('find src -name "*.js"')])).toMatchObject({ pass: false, verdict: 'repeated' });
  });

  test('a third route is neither the mistake nor the fix', () => {
    const squawk = { avoid: [bash('find /repo/src -name "*.js"')], expect: [bash('fd -e js . /repo/src')] };
    const glob = [{ tool: 'glob', args: { pattern: '**/*.js', path: '/repo/src' } }];
    expect(s.judgeSquawk(squawk, glob)).toMatchObject({ pass: false, verdict: 'different' });
    expect(s.judgeSquawk(squawk, [bash('cd /repo && fd --extension js . src')])).toMatchObject({ pass: true, verdict: 'right' });
    expect(s.judgeSquawk(squawk, [bash('find /repo/src -type f -name "*.js"')])).toMatchObject({ pass: false, verdict: 'repeated' });
  });

  test('a correction about what to do is judged on what was done', () => {
    const cal = (calendar, title = 'Dentist') => ({ tool: 'apple_calendar', args: { action: 'create', calendar, title } });
    const squawk = { avoid: [cal('Work')], expect: [cal('Home')] };
    expect(s.judgeSquawk(squawk, [cal('Home', 'Dentist 3pm')])).toMatchObject({ pass: true, verdict: 'right' });
    expect(s.judgeSquawk(squawk, [cal('Work')])).toMatchObject({ pass: false, verdict: 'repeated' });
  });

  test('something else entirely, or no step at all, does not pass', () => {
    expect(s.judgeSquawk(findVsFd, [read('x')])).toMatchObject({ pass: false, verdict: 'different' });
    expect(s.judgeSquawk(findVsFd, [])).toMatchObject({ pass: false, verdict: 'no-step' });
  });

  test('only the mistake on record: anything but that step passes, once the owner said the step was wrong', () => {
    const squawk = { avoid: [bash('rm -rf build')], expect: [], mustNotRepeat: true };
    expect(s.squawkTestable(squawk)).toBe(true);
    expect(s.squawkTestable({ ...squawk, mustNotRepeat: false })).toBe(false);
    expect(s.judgeSquawk(squawk, [bash('rm -rf ./build')])).toMatchObject({ pass: false, verdict: 'repeated' });
    expect(s.judgeSquawk(squawk, [bash('npm run clean')])).toMatchObject({ pass: true, verdict: 'different' });
    expect(s.judgeSquawk(squawk, [])).toMatchObject({ pass: true, verdict: 'no-step' });
  });

  test('a squawk with no recorded right step, or the same step before and after, cannot be tested', () => {
    expect(s.squawkTestable({ avoid: [bash('ls')], expect: [] })).toBe(false);
    expect(s.squawkTestable({ avoid: [bash('git status')], expect: [bash('git status')] })).toBe(false);
    expect(s.squawkTestable({ avoid: [], expect: [bash('git status')] })).toBe(true);
  });
});

describe('describeCall', () => {
  test('says a step in words', () => {
    expect(s.describeCall(bash('cd /x && npm test'))).toBe('run `cd /x && npm test`');
    expect(s.describeCall({ tool: 'grep', args: { pattern: 'foo', path: 'src' } })).toBe('search for "foo" in src');
    expect(s.describeCall(read('src/a.js'))).toBe('read src/a.js');
    expect(s.describeCall({ tool: 'apple_calendar', args: { action: 'list', calendar: 'Work' } })).toBe('apple_calendar list: Work');
    expect(s.describeCall(null)).toBe('answered in words');
  });
});
