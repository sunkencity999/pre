/**
 * Frontier CLIs (Claude Code, Codex, Gemini): which ones PRE offers, and how a
 * prompt reaches them.
 *
 * Nothing real is called. Stand-in CLIs sit on a scratch PATH (shell launchers
 * on macOS/Linux, .cmd launchers on Windows, which is how npm installs the real
 * ones), so the same checks run on all three systems:
 *   - a CLI that is not installed is not offered
 *   - the prompt arrives whole on standard input and never on the command line
 *   - Codex's answer is read from its answer file, not from its progress output
 *   - stopping and timing out end the CLI process
 */
const fs = require('fs');
const os = require('os');
const path = require('path');

// PRE's folder for these runs is a scratch one, not the real ~/.pre
jest.mock('os', () => {
  const real = jest.requireActual('os');
  const mockHome = require('fs').mkdtempSync(require('path').join(real.tmpdir(), 'pre-delegate-home-'));
  return { ...real, homedir: () => mockHome };
});

const IS_WIN = process.platform === 'win32';
const BIN = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-delegate-bin-'));
const EMPTY = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-delegate-none-'));
const HOME = os.homedir();

// The stand-in: reports its arguments, its folder and what came in on stdin.
const FAKE = `
const fs = require('fs');
const path = require('path');
const name = process.argv[2];
const args = process.argv.slice(3);
if (args.includes('--version')) { console.log(name + ' 9.9.9 (stand-in)'); process.exit(0); }
let input = '';
process.stdin.setEncoding('utf-8');
process.stdin.on('data', (c) => { input += c; });
process.stdin.on('end', () => {
  const mode = (input.match(/^MODE:(\\w+)/) || [])[1] || '';
  if (mode === 'fail') { console.error('Error: not logged in. Run the login command.'); process.exit(3); }
  if (mode === 'silent') { process.exit(0); }
  if (mode === 'hang') {
    fs.writeFileSync(path.join(__dirname, 'hang.pid'), String(process.pid));
    console.log('started');
    setInterval(() => {}, 1000);
    return;
  }
  const report = JSON.stringify({ name, args, cwd: process.cwd(), length: input.length, head: input.slice(0, 60), tail: input.slice(-60) });
  const o = args.indexOf('-o');
  if (name === 'codex' && o !== -1) {
    console.log('progress: reading the request, thinking...');
    fs.writeFileSync(args[o + 1], report);
  } else {
    console.log(report);
  }
});
`;

function installStandIn(name) {
  if (IS_WIN) {
    fs.writeFileSync(path.join(BIN, `${name}.cmd`), `@echo off\r\n"${process.execPath}" "%~dp0fake-cli.js" ${name} %*\r\n`);
  } else {
    const file = path.join(BIN, name);
    fs.writeFileSync(file, `#!/bin/sh\nexec "${process.execPath}" "${path.join(BIN, 'fake-cli.js')}" ${name} "$@"\n`);
    fs.chmodSync(file, 0o755);
  }
}

// Only the system's own folders besides the stand-ins: a CLI installed on this
// machine (~/.local/bin, Homebrew, npm's global folder) must not be found.
const SYSTEM_DIRS = IS_WIN
  ? [path.join(process.env.SystemRoot || 'C:\\Windows', 'System32'), process.env.SystemRoot || 'C:\\Windows']
  : ['/usr/bin', '/bin'];
const pathWith = (dir) => [dir, ...SYSTEM_DIRS].join(path.delimiter);

const savedPath = process.env.PATH;
let delegate;

beforeAll(() => {
  fs.writeFileSync(path.join(BIN, 'fake-cli.js'), FAKE);
  installStandIn('claude');
  installStandIn('codex'); // no gemini: it is "not installed"
  process.env.PATH = pathWith(BIN);
  delegate = require('../src/tools/delegate');
});

afterAll(() => {
  process.env.PATH = savedPath;
  for (const dir of [BIN, EMPTY, HOME]) fs.rmSync(dir, { recursive: true, force: true });
});

const alive = (pid) => { try { process.kill(pid, 0); return true; } catch { return false; } };
const waitFor = async (check, ms = 8000) => {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (check()) return true;
    await new Promise(r => setTimeout(r, 100));
  }
  return check();
};

describe('which frontier CLIs are offered', () => {
  test('an installed CLI is available, one that is not installed is not', () => {
    const all = delegate.checkAvailability({ refresh: true });
    expect(all.claude.available).toBe(true);
    expect(all.claude.version).toBe('claude 9.9.9 (stand-in)');
    expect(all.codex.available).toBe(true);
    expect(all.gemini.available).toBe(false);
    expect(all.gemini.path).toBeUndefined();
    expect(all.gemini.installHint).toMatch(/gemini-cli/);
    expect(delegate.availableDelegates()).toEqual(['claude', 'codex']);
  });

  test('with none installed, none is available', () => {
    process.env.PATH = pathWith(EMPTY);
    try {
      const all = delegate.checkAvailability({ refresh: true });
      expect(Object.values(all).map(d => d.available)).toEqual([false, false, false]);
      expect(delegate.availableDelegates()).toEqual([]);
    } finally {
      process.env.PATH = pathWith(BIN);
      delegate.checkAvailability({ refresh: true });
    }
  });

  test('the answer is remembered for a while instead of starting six processes per page load', () => {
    const first = delegate.checkAvailability({ refresh: true });
    expect(delegate.checkAvailability()).toBe(first);
    expect(delegate.checkAvailability({ refresh: true })).not.toBe(first);
  });
});

describe('sending a prompt', () => {
  // Characters that a shell or cmd.exe would act on, and more text than a command line holds
  const tricky = 'He said "hi" & left | <b>50%</b> ^caret %PATH% $(whoami) `id` ; rm -rf / \u00e9\u4e2d\n';
  const big = `${tricky}${'Research notes. '.repeat(20000)}\nEND-OF-PROMPT \u00e9`;

  test('Claude gets the whole prompt on standard input, none of it as an argument', async () => {
    const chunks = [];
    const r = await delegate.execute('claude', big, { onToken: c => chunks.push(c), timeout: 60000 });
    const got = JSON.parse(r.response);
    expect(got.name).toBe('claude');
    expect(got.args).toEqual(['-p', '--output-format', 'text', '--tools', '']);
    expect(got.length).toBe(big.length);
    expect(got.head).toBe(big.slice(0, 60));
    expect(got.tail).toBe(big.slice(-60));
    expect(chunks.join('')).toContain('"name":"claude"'); // streamed as it arrives
    expect(typeof r.duration).toBe('number');
  }, 90000);

  test("Codex runs non-interactively and its answer file is the answer", async () => {
    const chunks = [];
    const r = await delegate.execute('codex', big, { onToken: c => chunks.push(c), timeout: 60000 });
    expect(r.response).not.toMatch(/progress:/);
    const got = JSON.parse(r.response);
    expect(got.args.slice(0, 7)).toEqual(['exec', '--skip-git-repo-check', '--sandbox', 'read-only', '--ephemeral', '--color', 'never']);
    expect(got.args[got.args.length - 1]).toBe('-');
    expect(got.args.join(' ')).not.toContain('Research notes');
    expect(got.length).toBe(big.length);
    expect(got.tail).toBe(big.slice(-60));
    expect(chunks).toEqual([r.response]); // given to the caller once, cleaned
    // It runs in PRE's own folder, and the answer file is gone afterwards
    const work = path.join(HOME, '.pre', 'delegate');
    expect(fs.realpathSync(got.cwd)).toBe(fs.realpathSync(work));
    expect(fs.readdirSync(work)).toEqual([]);
  }, 90000);

  test('a CLI that fails says why', async () => {
    await expect(delegate.execute('claude', 'MODE:fail', { timeout: 30000 })).rejects.toThrow(/not logged in/);
  }, 60000);

  test('a CLI that answers nothing is an error, not an empty answer', async () => {
    await expect(delegate.execute('claude', 'MODE:silent', { timeout: 30000 })).rejects.toThrow(/gave no answer/);
  }, 60000);

  test('a CLI that is not installed is refused with how to install it', async () => {
    await expect(delegate.execute('gemini', 'hello')).rejects.toThrow(/not installed.*gemini-cli/);
  });

  test('an unknown name is refused', async () => {
    await expect(delegate.execute('nonexistent', 'hello')).rejects.toThrow('Unknown delegate');
  });

  test('Stop ends the CLI process', async () => {
    const pidFile = path.join(BIN, 'hang.pid');
    fs.rmSync(pidFile, { force: true });
    const ac = new AbortController();
    const run = delegate.execute('claude', 'MODE:hang', { signal: ac.signal, timeout: 60000 });
    const outcome = run.then(() => 'answered', e => e.message);
    expect(await waitFor(() => fs.existsSync(pidFile))).toBe(true);
    const pid = parseInt(fs.readFileSync(pidFile, 'utf-8'), 10);
    expect(alive(pid)).toBe(true);
    ac.abort();
    expect(await outcome).toBe('Cancelled');
    expect(await waitFor(() => !alive(pid))).toBe(true);
  }, 60000);

  test('a CLI that takes too long is ended and reported', async () => {
    const pidFile = path.join(BIN, 'hang.pid');
    fs.rmSync(pidFile, { force: true });
    await expect(delegate.execute('claude', 'MODE:hang', { timeout: 2500 })).rejects.toThrow(/timed out after/);
    const pid = parseInt(fs.readFileSync(pidFile, 'utf-8'), 10);
    expect(await waitFor(() => !alive(pid))).toBe(true);
  }, 60000);

  test('already stopped: nothing is started', async () => {
    const ac = new AbortController();
    ac.abort();
    await expect(delegate.execute('claude', 'hello', { signal: ac.signal })).rejects.toThrow('Cancelled');
  });
});

describe('Windows command line', () => {
  test('fixed arguments are quoted only where cmd.exe needs it', () => {
    const q = delegate._winQuote;
    expect(q('-p')).toBe('-p');
    expect(q('')).toBe('""');
    expect(q('read-only')).toBe('read-only');
    expect(q('answer file.txt')).toBe('"answer file.txt"');
    expect(q('a&b')).toBe('"a&b"');
  });
});
