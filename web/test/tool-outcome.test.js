// One rule for "did this tool step fail?" — and every place that shows a
// step's outcome uses it. (A screenshot that failed with "Error taking
// screenshot" was once shown as done, with a green tick, in the chat card and
// in the Live View: the page only knew "Error:".)

const fs = require('fs');
const path = require('path');
const outcome = require('../src/tool-outcome');

describe('tool-outcome: what counts as a failed step', () => {
  test.each([
    'Error: no such file',
    'Error: could not take a screenshot: PRE is running inside a container, which has no screen',
    'Error sending email: the mailbox is locked',
    'Error compiling calendar helper: swiftc exited with 1',
    'Error embedding batch 3/7: timeout',
    '  Error: leading space',
    'Error: first line\nmore detail below',
  ])('failed: %s', (text) => {
    expect(outcome.failed(text)).toBe(true);
  });

  test.each([
    'Screenshot saved: /tmp/pre_screenshot_1.png',
    'Errors: 0, warnings: 2',
    'No errors found',
    'Finder\nSafari',
    '{"action":"see","text":"[1] button \\"Save\\""}',
    'Erroring on purpose is not a prefix',
    '',
  ])('not failed: %s', (text) => {
    expect(outcome.failed(text)).toBe(false);
  });

  test('a line that only mentions an error further in is not a failure', () => {
    expect(outcome.failed('Compiled.\nError: unused variable')).toBe(false);
  });

  test('things that are not text are not failures', () => {
    expect(outcome.failed(undefined)).toBe(false);
    expect(outcome.failed(null)).toBe(false);
    expect(outcome.failed({ error: 'x' })).toBe(false);
  });

  test('errorClass is what came after "Error…:"', () => {
    expect(outcome.errorClass('Error: no such file')).toBe('no such file');
    expect(outcome.errorClass('Error sending email: the mailbox is locked')).toBe('the mailbox is locked');
    expect(outcome.errorClass('all good')).toBeNull();
  });
});

describe('the page and the terminal chat use the same rule', () => {
  const read = (rel) => fs.readFileSync(path.join(__dirname, '..', rel), 'utf-8');
  const RULE = outcome.FAILURE_RE.source;

  test('the chat card', () => {
    const src = read('public/js/chat.js');
    expect(src).toContain(`/${RULE}/.test(output || '')`);
    expect(src).toMatch(/serverSaysFailed === true/);
  });

  test('the Live View', () => {
    const src = read('public/js/panels/live-view.js');
    expect(src).toContain(`/${RULE}/.test(output)`);
    expect(src).toMatch(/msg\.failed === true/);
  });

  test('the page hands the server\'s verdict to the chat card', () => {
    expect(read('public/js/app.js')).toMatch(/Chat\.updateToolCard\(msg\.id, msg\.output, msg\.status, msg\.failed\)/);
  });

  test('the terminal chat', () => {
    const { summarizeResult } = require('../src/terminal-client');
    expect(summarizeResult('Error sending email: locked', 'done').failed).toBe(true);
    expect(summarizeResult('Sent.', 'done', true).failed).toBe(true);
    expect(summarizeResult('Sent.', 'done').failed).toBe(false);
  });
});

describe('no tool reports a failure in a form the rule misses', () => {
  // "Error taking screenshot" — the word Error, some words, and no colon —
  // is the form that slipped through. Scan the tool sources for it.
  const dir = path.join(__dirname, '..', 'src', 'tools');
  const files = fs.readdirSync(dir).filter((f) => f.endsWith('.js')).map((f) => path.join(dir, f));
  files.push(path.join(__dirname, '..', 'src', 'platform.js'));

  test('every returned "Error …" text has its colon', () => {
    const offenders = [];
    for (const file of files) {
      const lines = fs.readFileSync(file, 'utf-8').split('\n');
      lines.forEach((line, i) => {
        // return 'Error …'  /  return `Error …`  /  || 'Error …'
        const m = line.match(/(?:return|\|\|)\s*(['"`])(Error\b[^'"`]*)\1/);
        if (!m) return;
        const text = m[2].replace(/\$\{[^}]*\}/g, 'x');
        if (!outcome.failed(text)) offenders.push(`${path.basename(file)}:${i + 1}: ${m[2].slice(0, 60)}`);
      });
    }
    expect(offenders).toEqual([]);
  });

  test('the old stand-ins for a reason are gone', () => {
    const all = files.map((f) => fs.readFileSync(f, 'utf-8')).join('\n');
    expect(all).not.toMatch(/'Error taking screenshot'/);
    expect(all).not.toMatch(/Unable to list windows/);
    expect(all).not.toMatch(/Unable to gather display info/);
  });
});
