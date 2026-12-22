// The app icons: what they run (src/app-launcher.js, pre-open.js), the icon
// files themselves, and the scripts that put them where each system looks for
// apps (launchers/install-launchers.sh, launchers/install-launchers.ps1).
//
// The decisions are tested for all three systems on whichever one runs the
// suite, through the module's `_deps`. What only one system can do is tested
// there: the shell script is run for real on macOS and Linux, the PowerShell
// one on Windows.

'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');
const zlib = require('zlib');
const { spawnSync } = require('child_process');

const launcher = require('../src/app-launcher');
const icons = require('../../scripts/gen-icons');

const ROOT = path.resolve(__dirname, '..', '..');
const WEB = path.join(ROOT, 'web');
const ICON_DIR = path.join(WEB, 'public', 'icons');
const IS_WIN = process.platform === 'win32';

const has = (cmd, args) => {
  try { return spawnSync(cmd, args, { stdio: 'ignore' }).status === 0; } catch { return false; }
};
const HAVE_PWSH = has('pwsh', ['-NoProfile', '-Command', 'exit 0']);
const HAVE_BASH = !IS_WIN && has('bash', ['-c', 'exit 0']);

// ── A made-up machine ────────────────────────────────────────────────────────

const REAL_DEPS = { ...launcher._deps };
afterEach(() => { Object.assign(launcher._deps, REAL_DEPS); });

/**
 * Replace everything the launcher uses to touch the machine. Returns what it
 * was asked to do: { launch: [], run: [], written: [], mkdir: [] }.
 */
function machine({ platform = 'linux', env = {}, home, files = [], texts = {}, logs = {}, programs = {}, answers = [true], run, launch } = {}) {
  const calls = { launch: [], run: [], written: [], mkdir: [], slept: 0 };
  const queue = [...answers];
  Object.assign(launcher._deps, {
    platform: () => platform,
    env: () => env,
    home: () => home || (platform === 'win32' ? 'C:\\Users\\me' : '/home/me'),
    exists: (p) => files.includes(p),
    readText: (p) => { if (p in texts) return texts[p]; throw new Error('ENOENT'); },
    writePrivate: (p, text) => { calls.written.push({ p, text }); },
    mkdir: (p) => { calls.mkdir.push(p); },
    which: (name) => programs[name] || null,
    run: (file, args, opts) => { calls.run.push({ file, args, opts }); return run ? run(file, args) : { ok: false, out: '' }; },
    launch: (file, args, opts) => { calls.launch.push({ file, args, opts }); if (launch) return launch(file, args, opts); return 4242; },
    answers: async () => (queue.length > 1 ? queue.shift() : queue[0]),
    sleep: async () => { calls.slept++; },
    node: () => '/opt/node/bin/node',
    openLog: () => 7,
    fileSize: (p) => (p in logs ? logs[p].before : 0),
    readFrom: (p, offset) => (p in logs ? String(logs[p].text).slice(offset) : ''),
  });
  return calls;
}

const home = () => launcher._deps.home();
const tokenFile = () => path.join(home(), '.pre', 'auth-token');
const decodePs = (encoded) => Buffer.from(encoded, 'base64').toString('utf16le');

// ── Where PRE is ─────────────────────────────────────────────────────────────

describe('the address PRE is opened at', () => {
  test('port 7749 unless PRE_WEB_PORT names a usable one', () => {
    machine();
    expect(launcher.baseUrl()).toBe('http://localhost:7749');
    machine({ env: { PRE_WEB_PORT: '8123' } });
    expect(launcher.port()).toBe(8123);
    for (const bad of ['abc', '0', '70000', '-4']) {
      machine({ env: { PRE_WEB_PORT: bad } });
      expect(launcher.port()).toBe(7749);
    }
  });

  test('an install token rides in the fragment; anything that is not a token is ignored', () => {
    machine();
    expect(launcher.launchUrl()).toBe('http://localhost:7749/');

    machine();
    launcher._deps.readText = (p) => (p === tokenFile() ? 'abc-123_XYZ\n' : (() => { throw new Error('ENOENT'); })());
    expect(launcher.authToken()).toBe('abc-123_XYZ');
    expect(launcher.launchUrl()).toBe('http://localhost:7749/#token=abc-123_XYZ');

    launcher._deps.readText = () => 'ab"><script>';
    expect(launcher.authToken()).toBe('');
    expect(launcher.launchUrl()).toBe('http://localhost:7749/');
  });
});

// ── The server ───────────────────────────────────────────────────────────────

describe('making sure the server runs', () => {
  test('a server that answers is left alone', async () => {
    const calls = machine({ answers: [true] });
    await expect(launcher.ensureServer()).resolves.toEqual({ ok: true, started: false });
    expect(calls.launch).toEqual([]);
  });

  test('macOS and Linux: started through pre-server.sh, with a PATH that finds Node.js and a log', async () => {
    const calls = machine({ platform: 'linux', env: { PATH: '/usr/bin' }, answers: [false, false, true] });
    await expect(launcher.ensureServer()).resolves.toEqual({ ok: true, started: true });
    expect(calls.launch).toHaveLength(1);
    const { file, args, opts } = calls.launch[0];
    expect(file).toBe('bash');
    expect(args).toEqual([path.join(WEB, 'pre-server.sh')]);
    expect(opts.cwd).toBe(WEB);
    expect(opts.stdio).toEqual(['ignore', 7, 7]);
    expect(typeof opts.onExit).toBe('function');
    const dirs = opts.env.PATH.split(path.delimiter);
    expect(dirs).toEqual(expect.arrayContaining(['/opt/node/bin', '/opt/homebrew/bin', '/usr/local/bin', '/usr/bin']));
    expect(dirs.indexOf('/opt/node/bin')).toBeLessThan(dirs.indexOf('/usr/bin'));
    expect(calls.slept).toBe(2);
  });

  test('Windows: started through pre-server.ps1 -quiet, hidden', async () => {
    const calls = machine({ platform: 'win32', env: { Path: 'C:\\Windows' }, answers: [false, true] });
    await expect(launcher.ensureServer()).resolves.toEqual({ ok: true, started: true });
    const { file, args, opts } = calls.launch[0];
    expect(file).toBe('powershell.exe');
    expect(args).toEqual(['-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden', '-File', path.join(WEB, 'pre-server.ps1'), '-quiet']);
    expect(opts.env).toEqual({ Path: 'C:\\Windows' }); // Windows finds Node.js on its own PATH
  });

  test('a start script that gives up is reported at once, in its own words', async () => {
    const log = path.join('/home/me', '.pre', 'logs', 'launcher-server.log');
    const old = 'ERROR: something from last week\n';
    const calls = machine({
      platform: 'linux', answers: [false],
      logs: { [log]: { before: old.length, text: old + '  Starting PRE...\n\u001b[31mERROR: PRE is set to use its Ollama model, but Ollama is not installed.\u001b[0m\n       Install it from https://ollama.com/download, or run PRE\'s installer again to choose another model.\n' } },
      launch: (file, args, opts) => { opts.onExit(1); return 1; },
    });
    const r = await launcher.ensureServer(); // would otherwise wait 90 seconds
    expect(r).toEqual({
      ok: false, started: false,
      error: "PRE's server did not start. PRE is set to use its Ollama model, but Ollama is not installed. Install it from https://ollama.com/download, or run PRE's installer again to choose another model.",
    });
    expect(calls.slept).toBe(1);
  });

  test('without words of its own, the exit code and the log are named; on Windows the start log is read', async () => {
    machine({ platform: 'linux', answers: [false], launch: (f, a, opts) => { opts.onExit(3); } });
    const r = await launcher.ensureServer();
    expect(r.error).toBe(`PRE's server did not start (its start script ended with code 3). See ${path.join('/home/me', '.pre', 'logs', 'launcher-server.log')}.`);

    const startLog = path.join('C:\\Users\\me', '.pre', 'logs', 'server-start.log');
    machine({
      platform: 'win32', answers: [false],
      logs: { [startLog]: { before: 0, text: '2026-12-01 08:00:00  An older problem\r\n2026-12-18 09:30:00  Node.js was not found. Run install.cmd again.\r\n' } },
      launch: (f, a, opts) => { opts.onExit(1); },
    });
    const w = await launcher.ensureServer();
    expect(w.error).toBe("PRE's server did not start. Node.js was not found. Run install.cmd again.");
  });

  test('a program that cannot be started at all, and a start script that ends because PRE is already starting', async () => {
    machine({ answers: [false], launch: (f, a, opts) => { opts.onExit(-1, new Error('spawn bash ENOENT')); } });
    await expect(launcher.ensureServer()).resolves.toEqual({ ok: false, started: false, error: "PRE's server could not be started: spawn bash ENOENT" });

    // exit 0 is not a failure: keep waiting for the answer
    const calls = machine({ answers: [false, false, false, true], launch: (f, a, opts) => { opts.onExit(0); } });
    await expect(launcher.ensureServer()).resolves.toEqual({ ok: true, started: true });
    expect(calls.slept).toBe(3);
  });

  test('a server that never answers is an error that names the log', async () => {
    machine({ platform: 'linux', answers: [false] });
    const r = await launcher.ensureServer({ waitMs: 20 });
    expect(r.ok).toBe(false);
    expect(r.started).toBe(true);
    expect(r.error).toContain('did not answer on port 7749');
    expect(r.error).toContain(path.join('/home/me', '.pre', 'logs', 'launcher-server.log'));

    machine({ platform: 'win32', answers: [false] });
    const w = await launcher.ensureServer({ waitMs: 20 });
    expect(w.error).toContain('server-start.log');
  });

  test('a start that fails outright says so, and a missing log folder does not stop the start', async () => {
    machine({ answers: [false], launch: () => { throw new Error('spawn bash ENOENT'); } });
    await expect(launcher.ensureServer({ waitMs: 20 })).resolves.toEqual({
      ok: false, started: false, error: "PRE's server could not be started: spawn bash ENOENT",
    });

    const calls = machine({ answers: [false, true] });
    launcher._deps.openLog = () => { throw new Error('EACCES'); };
    await expect(launcher.ensureServer()).resolves.toEqual({ ok: true, started: true });
    expect(calls.launch[0].opts.stdio).toBe('ignore');
  });
});

// ── How the GUI is shown ─────────────────────────────────────────────────────

describe('how the GUI is shown', () => {
  const macApp = (dir) => path.join(dir, 'Contents', 'MacOS', 'pre-desktop');

  test('macOS: the window app where the installer put it, else the browser', () => {
    const installed = path.join('/home/me', 'Applications', 'PRE Desktop.app');
    machine({ platform: 'darwin', files: [macApp(installed)] });
    expect(launcher.guiPlan()).toEqual({ how: 'native-app', app: installed });

    machine({ platform: 'darwin', files: [macApp('/Applications/PRE Desktop.app')] });
    expect(launcher.guiPlan()).toEqual({ how: 'native-app', app: '/Applications/PRE Desktop.app' });

    machine({ platform: 'darwin', env: { PRE_DESKTOP_APP: '/tmp/x/PRE Desktop.app' }, files: [macApp('/tmp/x/PRE Desktop.app'), macApp(installed)] });
    expect(launcher.guiPlan().app).toBe('/tmp/x/PRE Desktop.app');

    machine({ platform: 'darwin' });
    expect(launcher.guiPlan()).toEqual({ how: 'browser' });
  });

  test('Windows: an app window of Chrome, Edge, Brave or Chromium, in that order', () => {
    const env = { ProgramFiles: 'C:\\Program Files', 'ProgramFiles(x86)': 'C:\\Program Files (x86)', LOCALAPPDATA: 'C:\\Users\\me\\AppData\\Local' };
    const edge = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
    const chrome = 'C:\\Users\\me\\AppData\\Local\\Google\\Chrome\\Application\\chrome.exe';

    machine({ platform: 'win32', env, files: [edge] });
    expect(launcher.guiPlan()).toEqual({ how: 'app-window', browser: edge, profile: path.join('C:\\Users\\me', '.pre', 'app-window') });

    machine({ platform: 'win32', env, files: [edge, chrome] });
    expect(launcher.guiPlan().browser).toBe(chrome);

    machine({ platform: 'win32', env });
    expect(launcher.guiPlan()).toEqual({ how: 'browser' });
  });

  test('Linux: the first Chrome-family browser on PATH, else the default browser', () => {
    machine({ platform: 'linux', programs: { chromium: '/usr/bin/chromium', 'brave-browser': '/usr/bin/brave-browser' } });
    expect(launcher.guiPlan()).toEqual({ how: 'app-window', browser: '/usr/bin/chromium', profile: path.join('/home/me', '.pre', 'app-window') });

    machine({ platform: 'linux', programs: { firefox: '/usr/bin/firefox' } });
    expect(launcher.guiPlan()).toEqual({ how: 'browser' });
  });

  test('PRE_APP_BROWSER names the browser: a path, or a program on PATH', () => {
    machine({ platform: 'linux', env: { PRE_APP_BROWSER: '/opt/vivaldi/vivaldi' }, files: ['/opt/vivaldi/vivaldi'], programs: { chromium: '/usr/bin/chromium' } });
    expect(launcher.guiPlan().browser).toBe('/opt/vivaldi/vivaldi');

    machine({ platform: 'linux', env: { PRE_APP_BROWSER: 'vivaldi' }, programs: { vivaldi: '/usr/bin/vivaldi' } });
    expect(launcher.guiPlan().browser).toBe('/usr/bin/vivaldi');

    // named but not there: no silent switch to another browser's window
    machine({ platform: 'linux', env: { PRE_APP_BROWSER: 'vivaldi' }, programs: { chromium: '/usr/bin/chromium' } });
    expect(launcher.guiPlan()).toEqual({ how: 'browser' });
  });

  test('the default browser when asked for: --browser, PRE_OPEN=browser', () => {
    const installed = path.join('/home/me', 'Applications', 'PRE Desktop.app');
    machine({ platform: 'darwin', files: [macApp(installed)] });
    expect(launcher.guiPlan({ browser: true })).toEqual({ how: 'browser' });

    for (const word of ['browser', 'Browser', 'tab']) {
      machine({ platform: 'linux', env: { PRE_OPEN: word }, programs: { chromium: '/usr/bin/chromium' } });
      expect(launcher.guiPlan()).toEqual({ how: 'browser' });
    }
  });
});

describe('the app window', () => {
  test('its own profile, PRE as the only page, and on Linux the window class of the desktop entry', () => {
    const calls = machine({ platform: 'linux' });
    const profile = path.join('/home/me', '.pre', 'app-window');
    expect(launcher.appWindowArgs()).toEqual([
      '--app=http://localhost:7749/',
      `--user-data-dir=${profile}`,
      '--no-first-run',
      '--no-default-browser-check',
      '--window-size=1320,880',
      '--class=pre-reasoning-engine',
    ]);
    expect(calls.written).toEqual([]);

    machine({ platform: 'win32', env: { PRE_WEB_PORT: '8001' } });
    const win = launcher.appWindowArgs();
    expect(win[0]).toBe('--app=http://localhost:8001/');
    expect(win.some((a) => a.startsWith('--class='))).toBe(false);
  });

  test('the desktop entry names the same window class', () => {
    const script = fs.readFileSync(path.join(WEB, 'launchers', 'install-launchers.sh'), 'utf-8');
    expect(script).toContain(`StartupWMClass=${launcher.WM_CLASS}`);
  });

  test('an install token never appears on the command line: the window opens a private page that redirects', () => {
    const calls = machine({ platform: 'linux', texts: { [path.join('/home/me', '.pre', 'auth-token')]: 'tok-777' } });
    const args = launcher.appWindowArgs();
    expect(args.join(' ')).not.toContain('tok-777');
    expect(calls.written).toHaveLength(1);
    const page = path.join('/home/me', '.pre', 'app-window', 'open.html');
    expect(calls.written[0].p).toBe(page);
    expect(calls.written[0].text).toContain('location.replace("http://localhost:7749/#token=tok-777")');
    expect(args[0]).toMatch(/^--app=file:\/\/\/.*open\.html$/);
  });

  test('PRE_APP_BROWSER_ARGS adds arguments', () => {
    machine({ platform: 'linux', env: { PRE_APP_BROWSER_ARGS: ' --ozone-platform=wayland   --force-device-scale-factor=1.5 ' } });
    expect(launcher.appWindowArgs().slice(-2)).toEqual(['--ozone-platform=wayland', '--force-device-scale-factor=1.5']);
  });
});

describe('switching to a window that is already open', () => {
  test('Windows: asks PowerShell for the window of the browser running on PRE\'s profile', () => {
    for (const [out, word] of [['focused', 'focused'], ['WARNING: x\r\nfound', 'found'], ['none', 'none'], ['', 'none'], ['something else', 'none']]) {
      const calls = machine({
        platform: 'win32', home: "C:\\Users\\O'Brien",
        env: { PSModulePath: 'C:\\Program Files\\PowerShell\\7\\Modules', Path: 'C:\\Windows' },
        run: () => ({ ok: true, out }),
      });
      expect(launcher.focusAppWindow('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe')).toBe(word);
      const { file, args, opts } = calls.run[0];
      expect(file).toBe('powershell.exe');
      expect(args.slice(0, -1)).toEqual(['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-EncodedCommand']);
      const script = decodePs(args[args.length - 1]);
      expect(script).toContain("$filter = \"Name='chrome.exe'\"");
      expect(script).toContain(`$needle = '${path.join("C:\\Users\\O''Brien", '.pre', 'app-window')}'`);
      // Windows PowerShell must not be handed PowerShell 7's module folders
      expect(opts.env).toEqual({ Path: 'C:\\Windows' });
    }
  });

  test('Linux: wmctrl by window class, else xdotool; nothing without a display', () => {
    let calls = machine({ platform: 'linux', env: {}, programs: { wmctrl: '/usr/bin/wmctrl' } });
    expect(launcher.focusAppWindow('/usr/bin/chromium')).toBe('none');
    expect(calls.run).toEqual([]);

    const list = [
      '0x02400003  0 gnome-terminal-server.Gnome-terminal  host Terminal',
      '0x03a00004  0 pre-reasoning-engine.Pre-reasoning-engine  host PRE',
    ].join('\n');
    calls = machine({
      platform: 'linux', env: { DISPLAY: ':0' }, programs: { wmctrl: '/usr/bin/wmctrl', xdotool: '/usr/bin/xdotool' },
      run: (file, args) => (args[0] === '-lx' ? { ok: true, out: list } : { ok: true, out: '' }),
    });
    expect(launcher.focusAppWindow('/usr/bin/chromium')).toBe('focused');
    expect(calls.run.map((c) => c.args)).toEqual([['-lx'], ['-ia', '0x03a00004']]);

    machine({ platform: 'linux', env: { DISPLAY: ':0' }, programs: { wmctrl: '/usr/bin/wmctrl' }, run: (f, args) => (args[0] === '-lx' ? { ok: true, out: list } : { ok: false, out: '' }) });
    expect(launcher.focusAppWindow('/usr/bin/chromium')).toBe('found');

    machine({ platform: 'linux', env: { DISPLAY: ':0' }, programs: { wmctrl: '/usr/bin/wmctrl' }, run: () => ({ ok: true, out: list.split('\n')[0] }) });
    expect(launcher.focusAppWindow('/usr/bin/chromium')).toBe('none');

    calls = machine({
      platform: 'linux', env: { DISPLAY: ':0' }, programs: { xdotool: '/usr/bin/xdotool' },
      run: (file, args) => (args[0] === 'search' ? { ok: true, out: '123\n456' } : { ok: true, out: '' }),
    });
    expect(launcher.focusAppWindow('/usr/bin/chromium')).toBe('focused');
    expect(calls.run.map((c) => c.args)).toEqual([['search', '--class', 'pre-reasoning-engine'], ['windowactivate', '456']]);

    machine({ platform: 'linux', env: { DISPLAY: ':0' } });
    expect(launcher.focusAppWindow('/usr/bin/chromium')).toBe('none');
  });

  test('macOS has nothing to look for: `open -a` switches to the running app', () => {
    const calls = machine({ platform: 'darwin' });
    expect(launcher.focusAppWindow()).toBe('none');
    expect(calls.run).toEqual([]);
  });
});

describe('opening the GUI', () => {
  test('nothing is shown when the server cannot be reached', async () => {
    const calls = machine({ platform: 'linux', answers: [false], programs: { chromium: '/usr/bin/chromium' } });
    const r = await launcher.openGui({ waitMs: 20 });
    expect(r).toMatchObject({ ok: false, how: null, switched: false });
    expect(r.error).toContain('did not answer');
    expect(calls.launch.map((c) => c.file)).toEqual(['bash']); // the start attempt only
  });

  test('macOS: `open -a` the window app', async () => {
    const app = path.join('/home/me', 'Applications', 'PRE Desktop.app');
    const calls = machine({ platform: 'darwin', files: [path.join(app, 'Contents', 'MacOS', 'pre-desktop')] });
    await expect(launcher.openGui()).resolves.toEqual({ ok: true, how: 'native-app', switched: false, startedServer: false });
    expect(calls.launch).toEqual([{ file: 'open', args: ['-a', app], opts: undefined }]);
  });

  test('an open app window is brought forward and no second one is started', async () => {
    const calls = machine({
      platform: 'linux', env: { DISPLAY: ':0' }, programs: { chromium: '/usr/bin/chromium', wmctrl: '/usr/bin/wmctrl' },
      run: (file, args) => (args[0] === '-lx' ? { ok: true, out: '0x1 0 pre-reasoning-engine.Pre-reasoning-engine h PRE' } : { ok: true, out: '' }),
    });
    await expect(launcher.openGui()).resolves.toEqual({ ok: true, how: 'app-window', switched: true, startedServer: false });
    expect(calls.launch).toEqual([]);
  });

  test('no window yet: the browser is started as an app window, after the server', async () => {
    const calls = machine({ platform: 'linux', env: { DISPLAY: ':0' }, answers: [false, true], programs: { chromium: '/usr/bin/chromium', wmctrl: '/usr/bin/wmctrl' } });
    await expect(launcher.openGui()).resolves.toEqual({ ok: true, how: 'app-window', switched: false, startedServer: true });
    expect(calls.launch.map((c) => c.file)).toEqual(['bash', '/usr/bin/chromium']);
    expect(calls.launch[1].args[0]).toBe('--app=http://localhost:7749/');
    expect(calls.launch[1].opts).toEqual({ windowsHide: false });
    expect(calls.mkdir).toEqual([path.join('/home/me', '.pre', 'app-window')]);
  });

  test('Windows: a window that is there but could not be raised gets a new one', async () => {
    const edge = 'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe';
    const calls = machine({ platform: 'win32', env: { ProgramFiles: 'C:\\Program Files' }, files: [edge], run: () => ({ ok: true, out: 'found' }) });
    await expect(launcher.openGui()).resolves.toMatchObject({ ok: true, how: 'app-window', switched: false });
    expect(calls.launch.map((c) => c.file)).toEqual([edge]);
  });

  test('the default browser: open, rundll32, xdg-open or gio', async () => {
    let calls = machine({ platform: 'darwin' });
    await expect(launcher.openGui()).resolves.toMatchObject({ ok: true, how: 'browser' });
    expect(calls.launch[0]).toMatchObject({ file: 'open', args: ['http://localhost:7749/'] });

    calls = machine({ platform: 'win32', env: {} });
    await launcher.openGui();
    expect(calls.launch[0]).toMatchObject({ file: 'rundll32.exe', args: ['url.dll,FileProtocolHandler', 'http://localhost:7749/'] });

    calls = machine({ platform: 'linux', programs: { 'xdg-open': '/usr/bin/xdg-open', gio: '/usr/bin/gio' } });
    await launcher.openGui();
    expect(calls.launch[0]).toMatchObject({ file: '/usr/bin/xdg-open', args: ['http://localhost:7749/'] });

    calls = machine({ platform: 'linux', programs: { gio: '/usr/bin/gio' } });
    await launcher.openGui();
    expect(calls.launch[0]).toMatchObject({ file: '/usr/bin/gio', args: ['open', 'http://localhost:7749/'] });

    machine({ platform: 'linux' });
    const r = await launcher.openGui();
    expect(r).toMatchObject({ ok: false, how: 'browser' });
    expect(r.error).toContain('http://localhost:7749');
  });
});

// ── The terminal chat ────────────────────────────────────────────────────────

describe('opening the terminal chat', () => {
  const cli = path.join(WEB, 'pre-cli.js');

  test('macOS: Terminal runs "PRE Terminal.command"', () => {
    const script = path.join(ROOT, 'PRE Terminal.command');
    machine({ platform: 'darwin', files: [script] });
    expect(launcher.terminalPlan()).toEqual({ file: 'open', args: ['-a', 'Terminal', script] });

    machine({ platform: 'darwin' });
    expect(launcher.terminalPlan().error).toContain('PRE Terminal.command is missing');
    expect(launcher.openTerminal().ok).toBe(false);
  });

  test('Windows: a new console window runs "PRE CLI.cmd"', () => {
    const calls = machine({ platform: 'win32' });
    const plan = launcher.terminalPlan();
    expect(plan.file).toBe('cmd.exe');
    expect(plan.args.slice(0, 3)).toEqual(['/c', 'start', 'PRE - Terminal']);
    expect(plan.args[3].endsWith('\\PRE CLI.cmd')).toBe(true);
    expect(launcher.openTerminal()).toEqual({ ok: true });
    expect(calls.launch[0].opts).toEqual({ windowsHide: false, cwd: 'C:\\Users\\me' });
  });

  test('Linux: $TERMINAL, else the first terminal program found, each with its own way to take a command', () => {
    machine({ platform: 'linux', env: { TERMINAL: 'kitty' }, programs: { kitty: '/usr/bin/kitty', 'gnome-terminal': '/usr/bin/gnome-terminal' } });
    expect(launcher.terminalPlan()).toEqual({ file: '/usr/bin/kitty', args: ['-e', '/opt/node/bin/node', cli] });

    machine({ platform: 'linux', programs: { 'gnome-terminal': '/usr/bin/gnome-terminal', xterm: '/usr/bin/xterm' } });
    expect(launcher.terminalPlan()).toEqual({ file: '/usr/bin/gnome-terminal', args: ['--', '/opt/node/bin/node', cli] });

    machine({ platform: 'linux', programs: { 'xdg-terminal-exec': '/usr/bin/xdg-terminal-exec', konsole: '/usr/bin/konsole' } });
    expect(launcher.terminalPlan()).toEqual({ file: '/usr/bin/xdg-terminal-exec', args: ['/opt/node/bin/node', cli] });

    machine({ platform: 'linux', programs: { wezterm: '/usr/bin/wezterm' } });
    expect(launcher.terminalPlan().args).toEqual(['start', '--', '/opt/node/bin/node', cli]);

    const calls = machine({ platform: 'linux', programs: { xterm: '/usr/bin/xterm' } });
    expect(launcher.openTerminal()).toEqual({ ok: true });
    expect(calls.launch[0]).toMatchObject({ file: '/usr/bin/xterm', args: ['-e', '/opt/node/bin/node', cli] });

    machine({ platform: 'linux' });
    expect(launcher.openTerminal()).toEqual({ ok: false, error: 'No terminal program was found. Open a terminal and run: pre-cli' });
  });

  test('a terminal that cannot be started is reported', () => {
    machine({ platform: 'linux', programs: { xterm: '/usr/bin/xterm' }, launch: () => { throw new Error('spawn EACCES'); } });
    expect(launcher.openTerminal()).toEqual({ ok: false, error: 'spawn EACCES' });
  });
});

describe('saying what went wrong to someone who clicked an icon', () => {
  test('a message on screen, in the way each system has; never an exception', () => {
    let calls = machine({ platform: 'darwin' });
    launcher.showProblem('The "server" did not answer');
    expect(calls.launch[0].file).toBe('osascript');
    expect(calls.launch[0].args[1]).toBe('display alert "PRE" message "The \\"server\\" did not answer"');

    calls = machine({ platform: 'win32', env: { PSModulePath: 'x', Path: 'C:\\Windows' } });
    launcher.showProblem("PRE's server did not answer");
    expect(calls.launch[0].file).toBe('powershell.exe');
    expect(decodePs(calls.launch[0].args[calls.launch[0].args.length - 1])).toContain("Show('PRE''s server did not answer', 'PRE')");
    expect(calls.launch[0].opts.env).toEqual({ Path: 'C:\\Windows' });

    calls = machine({ platform: 'linux', programs: { zenity: '/usr/bin/zenity', 'notify-send': '/usr/bin/notify-send' } });
    launcher.showProblem('x');
    expect(calls.launch[0]).toMatchObject({ file: '/usr/bin/zenity', args: ['--error', '--title=PRE', '--text=x'] });

    calls = machine({ platform: 'linux', programs: { 'notify-send': '/usr/bin/notify-send' } });
    launcher.showProblem('x');
    expect(calls.launch[0]).toMatchObject({ file: '/usr/bin/notify-send', args: ['PRE', 'x'] });

    calls = machine({ platform: 'linux' });
    expect(() => launcher.showProblem('x')).not.toThrow();
    expect(calls.launch).toEqual([]);

    machine({ platform: 'darwin', launch: () => { throw new Error('no osascript'); } });
    expect(() => launcher.showProblem('x')).not.toThrow();
  });
});

// ── pre-open, as the icons run it ────────────────────────────────────────────

describe('pre-open', () => {
  let scratch;
  beforeAll(() => {
    scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-open-'));
    // Chrome will not start for a Windows account without these (not that
    // anything is started here; the folder is simply a believable home)
    fs.mkdirSync(path.join(scratch, 'AppData', 'Local'), { recursive: true });
    fs.mkdirSync(path.join(scratch, 'AppData', 'Roaming'), { recursive: true });
  });
  afterAll(() => { fs.rmSync(scratch, { recursive: true, force: true }); });

  const open = (args, env = {}) => spawnSync(process.execPath, [path.join(WEB, 'pre-open.js'), ...args], {
    encoding: 'utf-8', timeout: 30000,
    env: { ...process.env, HOME: scratch, USERPROFILE: scratch, PRE_WEB_PORT: '7999', PRE_OPEN: '', PRE_APP_BROWSER: '', PRE_DESKTOP_APP: '', ...env },
  });

  test('--help says what it does', () => {
    const r = open(['--help']);
    expect(r.status).toBe(0);
    expect(r.stdout).toContain('pre-open terminal');
    expect(r.stdout).toContain('--browser');
  });

  test('an argument it does not know is refused (exit 2) before anything is done', () => {
    for (const args of [['--nope'], ['window'], ['gui', 'terminal']]) {
      const r = open(args);
      expect(r.status).toBe(2);
      expect(r.stderr).toContain('unknown argument');
      expect(r.stdout).toBe('');
    }
  });

  test('--plan prints what would be done and does nothing', () => {
    const r = open(['--plan'], { PRE_OPEN: 'browser' });
    expect(r.status).toBe(0);
    const plan = JSON.parse(r.stdout);
    expect(plan.mode).toBe('gui');
    expect(plan.url).toBe('http://localhost:7999');
    expect(plan.show).toEqual({ how: 'browser' });
    expect(plan.server.file).toBe(IS_WIN ? 'powershell.exe' : 'bash');
    expect(fs.existsSync(path.join(scratch, '.pre'))).toBe(false);

    const g = JSON.parse(open(['gui', '--plan']).stdout);
    expect(['native-app', 'app-window', 'browser']).toContain(g.show.how);

    const t = open(['terminal', '--plan']);
    expect(t.status).toBe(0);
    const term = JSON.parse(t.stdout);
    expect(term.mode).toBe('terminal');
    expect(typeof (term.terminal.file || term.terminal.error)).toBe('string');
  });
});

// ── The icon files ───────────────────────────────────────────────────────────

/** A PNG of plain RGBA rows (no filtering), as small as the format allows. */
function makePng(width, height, rgba) {
  const chunk = (type, data) => {
    const head = Buffer.alloc(8);
    head.writeUInt32BE(data.length, 0);
    head.write(type, 4, 'ascii');
    return Buffer.concat([head, data, Buffer.alloc(4)]); // the reader does not check the CRC
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0); ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; ihdr[9] = 6;
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(Buffer.from([0]), rgba.subarray(y * width * 4, (y + 1) * width * 4));
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(Buffer.concat(rows))), chunk('IEND', Buffer.alloc(0)),
  ]);
}

/** The pictures in an .ico file: [{ size, bits, data }]. */
function readIco(buf) {
  expect(buf.readUInt16LE(0)).toBe(0);
  expect(buf.readUInt16LE(2)).toBe(1); // 1 = icon
  const count = buf.readUInt16LE(4);
  const out = [];
  let expected = 6 + count * 16;
  for (let i = 0; i < count; i++) {
    const at = 6 + i * 16;
    const length = buf.readUInt32LE(at + 8);
    const offset = buf.readUInt32LE(at + 12);
    expect(offset).toBe(expected); // pictures follow each other with no gap
    expected = offset + length;
    out.push({ size: buf[at] || 256, height: buf[at + 1] || 256, planes: buf.readUInt16LE(at + 4), bits: buf.readUInt16LE(at + 6), data: buf.subarray(offset, offset + length) });
  }
  expect(expected).toBe(buf.length);
  return out;
}

const pngSize = (buf) => ({ width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) });

describe('the icon files', () => {
  test('a PNG is decoded to its pixels, and an icon picture stores them bottom-up as BGRA with a mask', () => {
    // 2 x 2: red, see-through / green (half), blue
    const rgba = Buffer.from([255, 0, 0, 255, 9, 9, 9, 0, 0, 255, 0, 128, 0, 0, 255, 255]);
    const decoded = icons.decodePng(makePng(2, 2, rgba));
    expect(decoded.width).toBe(2);
    expect(decoded.height).toBe(2);
    expect([...decoded.rgba]).toEqual([...rgba]);

    const bmp = icons.icoBitmap(decoded);
    expect(bmp.readUInt32LE(0)).toBe(40);
    expect(bmp.readInt32LE(4)).toBe(2);
    expect(bmp.readInt32LE(8)).toBe(4);      // colour rows + mask rows
    expect(bmp.readUInt16LE(14)).toBe(32);
    expect([...bmp.subarray(40, 56)]).toEqual([
      0, 255, 0, 128, 255, 0, 0, 255,       // bottom row first: green, blue (as B G R A)
      0, 0, 255, 255, 9, 9, 9, 0,           // then the top row: red, see-through
    ]);
    expect([...bmp.subarray(56)]).toEqual([0, 0, 0, 0, 0x40, 0, 0, 0]); // mask: only the see-through pixel
    expect(() => icons.decodePng(Buffer.from('not a picture at all'))).toThrow('not a PNG');
  });

  test('an .ico holds bitmaps below 256 px and the PNG itself at 256', () => {
    const small = makePng(16, 16, Buffer.alloc(16 * 16 * 4, 200));
    const large = makePng(256, 256, Buffer.alloc(256 * 256 * 4, 100));
    const pictures = readIco(icons.buildIco([{ size: 16, png: small }, { size: 256, png: large }]));
    expect(pictures.map((p) => p.size)).toEqual([16, 256]);
    expect(pictures[0].data.readUInt32LE(0)).toBe(40);
    expect(pictures[0].data.length).toBe(40 + 16 * 16 * 4 + 16 * 4);
    expect(Buffer.compare(pictures[1].data, large)).toBe(0);
  });

  test.each(['pre', 'pre-terminal'])('%s.ico has every size Windows asks for, and the same pictures as the PNG files', (name) => {
    const pictures = readIco(fs.readFileSync(path.join(ICON_DIR, `${name}.ico`)));
    expect(pictures.map((p) => p.size)).toEqual(icons.ICO_SIZES);
    for (const p of pictures) {
      expect(p.height).toBe(p.size);
      expect(p.planes).toBe(1);
      expect(p.bits).toBe(32);
      const file = path.join(ICON_DIR, `${name}-${p.size}.png`);
      if (p.size >= 256) {
        expect(pngSize(p.data)).toEqual({ width: 256, height: 256 });
        expect(Buffer.compare(p.data, fs.readFileSync(file))).toBe(0);
      } else {
        expect(p.data.readUInt32LE(0)).toBe(40);
        expect(p.data.readInt32LE(4)).toBe(p.size);
        expect(p.data.readInt32LE(8)).toBe(p.size * 2);
        if (fs.existsSync(file)) expect(Buffer.compare(p.data, icons.icoBitmap(icons.decodePng(fs.readFileSync(file))))).toBe(0);
      }
    }
  });

  test('every PNG is the size its name says, with a picture in it and see-through corners', () => {
    const names = [
      ...icons.PNG_SIZES.map((s) => [`pre-${s}.png`, s]),
      ...[16, 24, 32, 48, 64, 128, 256].map((s) => [`pre-terminal-${s}.png`, s]),
    ];
    for (const [name, size] of names) {
      const buf = fs.readFileSync(path.join(ICON_DIR, name));
      expect({ name, ...pngSize(buf) }).toEqual({ name, width: size, height: size });
      const { rgba } = icons.decodePng(buf);
      const alpha = (x, y) => rgba[(y * size + x) * 4 + 3];
      expect({ name, corner: alpha(0, 0) }).toEqual({ name, corner: 0 });
      expect({ name, centre: alpha(size >> 1, size >> 1) }).toEqual({ name, centre: 255 });
    }
  });

  test.each([
    ['engine/PRE Desktop.app/Contents/Resources/AppIcon.icns'],
    ['web/launchers/macos/PRE Terminal.app/Contents/Resources/AppIcon.icns'],
  ])('%s is a complete macOS icon', (rel) => {
    const buf = fs.readFileSync(path.join(ROOT, rel));
    expect(buf.toString('ascii', 0, 4)).toBe('icns');
    expect(buf.readUInt32BE(4)).toBe(buf.length);
    const types = [];
    for (let pos = 8; pos < buf.length; pos += buf.readUInt32BE(pos + 4)) {
      expect(buf.readUInt32BE(pos + 4)).toBeGreaterThan(8);
      types.push(buf.toString('ascii', pos, pos + 4));
    }
    // 16, 32, 128, 256 and 512 px, and the double-density ones the Dock uses
    expect(types).toEqual(expect.arrayContaining(['ic04', 'ic05', 'ic07', 'ic08', 'ic09', 'ic11', 'ic12', 'ic13', 'ic14']));
  });

  test('both macOS apps name their program and their icon', () => {
    const gui = fs.readFileSync(path.join(ROOT, 'engine', 'PRE Desktop.app', 'Contents', 'Info.plist'), 'utf-8');
    const term = fs.readFileSync(path.join(WEB, 'launchers', 'macos', 'PRE Terminal.app', 'Contents', 'Info.plist'), 'utf-8');
    const value = (plist, key) => (plist.match(new RegExp(`<key>${key}</key>\\s*<string>([^<]*)</string>`)) || [])[1];
    expect(value(gui, 'CFBundleExecutable')).toBe('pre-desktop');
    expect(value(term, 'CFBundleExecutable')).toBe('pre-terminal');
    expect(value(gui, 'CFBundleIconFile')).toBe('AppIcon');
    expect(value(term, 'CFBundleIconFile')).toBe('AppIcon');
    expect(value(gui, 'CFBundleIdentifier')).not.toBe(value(term, 'CFBundleIdentifier'));
    expect(term).toMatch(/<key>LSUIElement<\/key>\s*<true\/>/); // no second Dock icon next to Terminal's
  });

  test('the page offers itself as an installable app, with icons that exist', () => {
    const page = fs.readFileSync(path.join(WEB, 'public', 'index.html'), 'utf-8');
    expect(page).toContain('<link rel="manifest" href="manifest.webmanifest">');
    const linked = [...page.matchAll(/<link rel="(?:icon|apple-touch-icon)"[^>]*href="([^"]+)"/g)].map((m) => m[1]);
    expect(linked.length).toBeGreaterThanOrEqual(4);
    for (const href of linked) expect({ href, there: fs.existsSync(path.join(WEB, 'public', href)) }).toEqual({ href, there: true });

    const manifest = JSON.parse(fs.readFileSync(path.join(WEB, 'public', 'manifest.webmanifest'), 'utf-8'));
    expect(manifest.short_name).toBe('PRE');
    expect(manifest.display).toBe('standalone');
    expect(manifest.start_url).toBe('./');
    expect(manifest.icons.map((i) => i.sizes)).toEqual(expect.arrayContaining(['192x192', '512x512']));
    for (const icon of manifest.icons) {
      const [w, h] = icon.sizes.split('x').map(Number);
      expect(pngSize(fs.readFileSync(path.join(WEB, 'public', icon.src)))).toEqual({ width: w, height: h });
    }
  });
});

// ── The installers ───────────────────────────────────────────────────────────

describe('every installer and updater installs the icons', () => {
  const read = (rel) => fs.readFileSync(path.join(ROOT, rel), 'utf-8');

  test.each(['install.sh', 'install-linux.sh', 'update.sh'])('%s runs install-launchers.sh', (rel) => {
    expect(read(rel)).toMatch(/bash "\$WEB_DIR\/launchers\/install-launchers\.sh" --quiet/);
  });

  test.each(['install.ps1', 'update.ps1'])('%s runs install-launchers.ps1', (rel) => {
    expect(read(rel)).toContain('launchers\\install-launchers.ps1');
  });

  test('`make install` in engine/ does too', () => {
    expect(read('engine/Makefile')).toContain('launchers/install-launchers.sh');
  });

  test('the Windows shortcuts are what the launcher scripts describe', () => {
    const ps = read('web/launchers/install-launchers.ps1');
    expect(ps).toContain("'PRE.lnk'");
    expect(ps).toContain("'PRE Terminal.lnk'");
    expect(ps).toContain("'pre.ico'");
    expect(ps).toContain("'pre-terminal.ico'");
    expect(ps).toContain('-WindowStyle Hidden -File');
    expect(read('web/launchers/pre-app.ps1')).toContain("'pre-open.js'");
    for (const needed of ['web/launchers/pre-app.ps1', 'PRE CLI.cmd', 'web/public/icons/pre.ico', 'web/public/icons/pre-terminal.ico']) {
      expect({ needed, there: fs.existsSync(path.join(ROOT, needed)) }).toEqual({ needed, there: true });
    }
  });
});

/** The arguments of a desktop entry's Exec line, undone as the format describes. */
function execArgs(value) {
  // 1. the escapes every string value has
  const text = value.replace(/\\(.)/g, (m, c) => ({ s: ' ', n: '\n', t: '\t', r: '\r', '\\': '\\' }[c] || m));
  // 2. the quoting of the Exec key
  const args = [];
  let i = 0;
  while (i < text.length) {
    if (text[i] === ' ') { i++; continue; }
    let arg = '';
    if (text[i] === '"') {
      i++;
      while (i < text.length && text[i] !== '"') {
        if (text[i] === '\\' && i + 1 < text.length) { arg += text[i + 1]; i += 2; } else { arg += text[i]; i++; }
      }
      i++;
    } else {
      while (i < text.length && text[i] !== ' ') { arg += text[i]; i++; }
    }
    args.push(arg.replace(/%%/g, '%'));
  }
  return args;
}

const entryValue = (text, key, group = 'Desktop Entry') => {
  const start = text.indexOf(`[${group}]`);
  const rest = text.slice(start + group.length + 2);
  const end = rest.search(/^\[/m);
  const body = end === -1 ? rest : rest.slice(0, end);
  const m = body.match(new RegExp(`^${key}=(.*)$`, 'm'));
  return m ? m[1] : null;
};

(HAVE_BASH ? describe : describe.skip)('install-launchers.sh, run for real in a scratch folder', () => {
  let tmp, tree, script;
  const run = (args, env) => spawnSync('bash', [script, ...args], {
    encoding: 'utf-8', timeout: 60000,
    env: { ...process.env, HOME: path.join(tmp, 'home'), PRE_LAUNCHERS_NO_REGISTER: '1', ...env },
  });

  beforeAll(() => {
    tmp = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'pre-launchers-')));
    // A copy of the parts of PRE the script reads, in a folder whose name has
    // everything a desktop entry has to quote. No Swift source in it: the
    // script must not compile anything during a test.
    tree = path.join(tmp, 'my $pre 100% "here"');
    fs.mkdirSync(path.join(tree, 'web'), { recursive: true });
    fs.mkdirSync(path.join(tmp, 'home'), { recursive: true });
    fs.cpSync(path.join(WEB, 'launchers'), path.join(tree, 'web', 'launchers'), { recursive: true });
    fs.cpSync(ICON_DIR, path.join(tree, 'web', 'public', 'icons'), { recursive: true });
    for (const rel of ['Contents/Info.plist', 'Contents/Resources/AppIcon.icns']) {
      const to = path.join(tree, 'engine', 'PRE Desktop.app', rel);
      fs.mkdirSync(path.dirname(to), { recursive: true });
      fs.copyFileSync(path.join(ROOT, 'engine', 'PRE Desktop.app', rel), to);
    }
    fs.copyFileSync(path.join(ROOT, 'PRE Terminal.command'), path.join(tree, 'PRE Terminal.command'));
    fs.writeFileSync(path.join(tree, 'web', 'pre-open.js'), '// stand-in\n');
    script = path.join(tree, 'web', 'launchers', 'install-launchers.sh');
  });
  afterAll(() => { fs.rmSync(tmp, { recursive: true, force: true }); });

  test('--help explains itself; an unknown argument is refused', () => {
    const help = run(['--help'], {});
    expect(help.status).toBe(0);
    expect(help.stdout).toContain('--uninstall');
    expect(help.stdout).not.toMatch(/^#/m);
    const bad = run(['--everything'], {});
    expect(bad.status).toBe(2);
    expect(bad.stderr).toContain('unknown argument --everything');
  });

  describe('Linux', () => {
    const data = () => path.join(tmp, 'data');
    const env = () => ({ PRE_LAUNCHERS_OS: 'Linux', XDG_DATA_HOME: data(), PRE_LAUNCHER_NODE: '/opt/my node/bin/node' });

    test('writes both entries and the icons, quietly', () => {
      const r = run(['--quiet'], env());
      expect(r.stderr).toBe('');
      expect(r.stdout).toBe('');
      expect(r.status).toBe(0);

      const gui = fs.readFileSync(path.join(data(), 'applications', 'pre.desktop'), 'utf-8');
      const term = fs.readFileSync(path.join(data(), 'applications', 'pre-terminal.desktop'), 'utf-8');
      expect(gui.includes('\r')).toBe(false);

      // the paths survive the entry format's quoting, spaces, $, % and " included
      const opener = path.join(tree, 'web', 'pre-open.js');
      expect(execArgs(entryValue(gui, 'Exec'))).toEqual(['/opt/my node/bin/node', opener, 'gui']);
      expect(execArgs(entryValue(gui, 'Exec', 'Desktop Action terminal'))).toEqual(['/opt/my node/bin/node', opener, 'terminal']);
      expect(execArgs(entryValue(gui, 'Exec', 'Desktop Action browser'))).toEqual(['/opt/my node/bin/node', opener, 'gui', '--browser']);
      expect(execArgs(entryValue(term, 'Exec'))).toEqual(['/opt/my node/bin/node', path.join(tree, 'web', 'pre-cli.js')]);

      expect(entryValue(gui, 'Name')).toBe('PRE');
      expect(entryValue(gui, 'Icon')).toBe('pre');
      expect(entryValue(gui, 'Terminal')).toBe('false');
      expect(entryValue(gui, 'StartupWMClass')).toBe(launcher.WM_CLASS);
      expect(entryValue(gui, 'Actions')).toBe('terminal;browser;');
      expect(entryValue(gui, 'Name', 'Desktop Action terminal')).toBe('Terminal Chat');
      expect(entryValue(term, 'Name')).toBe('PRE Terminal');
      expect(entryValue(term, 'Icon')).toBe('pre-terminal');
      expect(entryValue(term, 'Terminal')).toBe('true');
      // one main category each, or the app shows up twice in a menu
      expect(entryValue(gui, 'Categories')).toBe('Utility;');
      expect(entryValue(term, 'Categories')).toBe('Utility;ConsoleOnly;');

      // every icon the entries name, in the icon theme's folders
      for (const size of [16, 24, 32, 48, 64, 128, 256, 512]) {
        const icon = path.join(data(), 'icons', 'hicolor', `${size}x${size}`, 'apps', 'pre.png');
        expect(pngSize(fs.readFileSync(icon))).toEqual({ width: size, height: size });
      }
      for (const size of [16, 24, 32, 48, 64, 128, 256]) {
        expect(fs.existsSync(path.join(data(), 'icons', 'hicolor', `${size}x${size}`, 'apps', 'pre-terminal.png'))).toBe(true);
      }
    });

    (has('desktop-file-validate', ['--help']) ? test : test.skip)('the entries pass desktop-file-validate', () => {
      expect(run(['--quiet'], env()).status).toBe(0);
      for (const name of ['pre.desktop', 'pre-terminal.desktop']) {
        const r = spawnSync('desktop-file-validate', ['--warn-kde', path.join(data(), 'applications', name)], { encoding: 'utf-8' });
        expect({ name, out: (r.stdout + r.stderr).trim() }).toEqual({ name, out: '' });
        expect(r.status).toBe(0);
      }
    });

    test('says what it did unless --quiet, and --uninstall takes it all away again', () => {
      const r = run([], env());
      expect(r.status).toBe(0);
      expect(r.stdout).toContain('PRE and PRE Terminal -> the app launcher');

      const gone = run(['--uninstall', '--quiet'], env());
      expect(gone.status).toBe(0);
      // (update-desktop-database, where installed, keeps its own cache file there)
      expect(fs.readdirSync(path.join(data(), 'applications')).filter((f) => f.endsWith('.desktop'))).toEqual([]);
      for (const size of [16, 256, 512]) {
        expect(fs.readdirSync(path.join(data(), 'icons', 'hicolor', `${size}x${size}`, 'apps'))).toEqual([]);
      }
    });
  });

  describe('macOS', () => {
    const apps = () => path.join(tmp, 'Applications');
    const env = () => ({ PRE_LAUNCHERS_OS: 'Darwin', PRE_APPS_DIR: apps() });
    const gui = (...rest) => path.join(apps(), 'PRE Desktop.app', 'Contents', ...rest);
    const term = (...rest) => path.join(apps(), 'PRE Terminal.app', 'Contents', ...rest);
    const executable = (p) => (fs.statSync(p).mode & 0o111) !== 0;

    test('without the compiled window, PRE Desktop.app gets the program that opens the browser', () => {
      const r = run([], env());
      expect(r.stderr).toBe('');
      expect(r.status).toBe(0);
      expect(r.stdout).toContain('opens the browser');

      expect(fs.readFileSync(gui('Resources', 'pre-home'), 'utf-8')).toBe(tree + '\n');
      expect(fs.existsSync(gui('Info.plist'))).toBe(true);
      expect(fs.statSync(gui('Resources', 'AppIcon.icns')).size).toBeGreaterThan(10000);
      expect(fs.readFileSync(gui('MacOS', 'pre-desktop'), 'utf-8')).toBe(fs.readFileSync(path.join(WEB, 'launchers', 'macos', 'pre-desktop.sh'), 'utf-8'));
      expect(executable(gui('MacOS', 'pre-desktop'))).toBe(true);

      // the installed app finds PRE from where it now is
      const paths = spawnSync('bash', [gui('MacOS', 'pre-desktop'), '--print-paths'], { encoding: 'utf-8', env: { ...process.env, PRE_HOME: '' } });
      expect(paths.stdout).toContain(`launcher: ${path.join(tree, 'web', 'pre-open.js')} (found)`);
      expect(paths.status).toBe(0);
    });

    test('PRE Terminal.app is installed next to it and knows where PRE is', () => {
      expect(run(['--quiet'], env()).status).toBe(0);
      expect(fs.readFileSync(term('Resources', 'pre-home'), 'utf-8')).toBe(tree + '\n');
      expect(executable(term('MacOS', 'pre-terminal'))).toBe(true);
      expect(fs.existsSync(term('Info.plist'))).toBe(true);
      expect(fs.statSync(term('Resources', 'AppIcon.icns')).size).toBeGreaterThan(10000);
      // the bundle in the repository carries no install-specific file
      expect(fs.existsSync(path.join(WEB, 'launchers', 'macos', 'PRE Terminal.app', 'Contents', 'Resources', 'pre-home'))).toBe(false);
    });

    test('with the compiled window, that is what the app runs; a second run replaces the first', () => {
      const native = path.join(tree, 'engine', 'PRE Desktop.app', 'Contents', 'MacOS', 'pre-desktop');
      fs.mkdirSync(path.dirname(native), { recursive: true });
      fs.writeFileSync(native, '#!/bin/bash\necho compiled stand-in\n', { mode: 0o755 });
      try {
        const r = run([], env());
        expect(r.status).toBe(0);
        expect(r.stdout).toContain('native window');
        expect(fs.readFileSync(gui('MacOS', 'pre-desktop'), 'utf-8')).toContain('compiled stand-in');
        expect(executable(gui('MacOS', 'pre-desktop'))).toBe(true);
      } finally {
        fs.rmSync(path.dirname(native), { recursive: true, force: true });
      }
    });

    test('--uninstall removes both apps and nothing else', () => {
      expect(run(['--quiet'], env()).status).toBe(0);
      fs.writeFileSync(path.join(apps(), 'Other.txt'), 'keep');
      expect(run(['--uninstall', '--quiet'], env()).status).toBe(0);
      expect(fs.readdirSync(apps())).toEqual(['Other.txt']);
    });

    test('a PRE folder that is not all there is an error, not half an app', () => {
      const icns = path.join(tree, 'engine', 'PRE Desktop.app', 'Contents', 'Resources', 'AppIcon.icns');
      const aside = icns + '.aside';
      fs.renameSync(icns, aside);
      try {
        const r = run(['--quiet'], env());
        expect(r.status).toBe(1);
        expect(r.stderr).toContain('the macOS icon is missing');
      } finally {
        fs.renameSync(aside, icns);
      }
    });
  });
});

// ── The focus script (Windows) ───────────────────────────────────────────────

describe('the script that brings the app window forward on Windows', () => {
  const script = launcher.windowsFocusScript('C:\\Users\\me\\.pre\\app-window', 'msedge.exe');

  test('is laid out for PowerShell: the C# block on lines of its own', () => {
    const lines = script.split('\r\n');
    expect(lines).toContain("Add-Type @'");
    expect(lines).toContain("'@");
    expect(script).not.toMatch(/[^\x09\x0a\x0d\x20-\x7e]/); // ASCII
    expect(lines[lines.length - 1]).toContain("'focused'");
  });

  (HAVE_PWSH ? test : test.skip)('parses, and its C# compiles', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-focus-'));
    try {
      const file = path.join(dir, 'focus.ps1');
      fs.writeFileSync(file, script);
      const typeOnly = path.join(dir, 'type.ps1');
      fs.writeFileSync(typeOnly, script.slice(script.indexOf("Add-Type @'"), script.indexOf("\r\n'@") + 4) + "\r\n[PreAppWindow].GetMethod('Show').ReturnType.Name\r\n");
      const check = [
        '$errors = $null; $tokens = $null',
        `[void][System.Management.Automation.Language.Parser]::ParseFile('${file.replace(/'/g, "''")}', [ref]$tokens, [ref]$errors)`,
        'if ($errors.Count) { $errors | ForEach-Object { "parse: $($_.Message)" }; exit 1 }',
        `& '${typeOnly.replace(/'/g, "''")}'`,
      ].join('\n');
      const r = spawnSync('pwsh', ['-NoProfile', '-NonInteractive', '-Command', check], { encoding: 'utf-8', timeout: 120000 });
      expect(r.stderr).toBe('');
      expect(r.stdout.trim()).toBe('Boolean');
      expect(r.status).toBe(0);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 130000);
});

// ── Windows, for real ────────────────────────────────────────────────────────

(IS_WIN ? describe : describe.skip)('on Windows', () => {
  // As the launcher starts it: without PowerShell 7's module folders, which
  // Jest's own environment has when the suite is started from PowerShell 7.
  const psEnv = () => {
    const env = { ...process.env };
    for (const key of Object.keys(env)) if (/^psmodulepath$/i.test(key)) delete env[key];
    return env;
  };
  const ps = (args, opts = {}) => spawnSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', ...args], { encoding: 'utf-8', timeout: 120000, env: psEnv(), ...opts });
  const psCommand = (text) => ps(['-EncodedCommand', Buffer.from(text, 'utf16le').toString('base64')]);
  // Given -EncodedCommand, Windows PowerShell writes its error stream as XML
  // ("#< CLIXML"), and that includes progress notes such as "Preparing modules
  // for first use." Only an error record there is an error.
  const psErrors = (r) => (/<S S="Error">|S="error"/i.test(r.stderr) || !/^\s*(#< CLIXML[\s\S]*)?$/.test(r.stderr) ? r.stderr : '');
  const q = (s) => `'${String(s).replace(/'/g, "''")}'`;

  let tmp;
  beforeAll(() => { tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-shortcuts-')); });
  afterAll(() => { fs.rmSync(tmp, { recursive: true, force: true }); });

  const installer = path.join(WEB, 'launchers', 'install-launchers.ps1');
  const readLink = (file) => {
    const r = psCommand([
      '$s = New-Object -ComObject WScript.Shell',
      `$l = $s.CreateShortcut(${q(file)})`,
      "'target=' + $l.TargetPath", "'args=' + $l.Arguments", "'icon=' + $l.IconLocation",
      "'dir=' + $l.WorkingDirectory", "'style=' + $l.WindowStyle", "'about=' + $l.Description",
    ].join('\r\n'));
    const out = {};
    for (const line of r.stdout.split(/\r?\n/)) {
      const at = line.indexOf('=');
      if (at > 0) out[line.slice(0, at)] = line.slice(at + 1);
    }
    return out;
  };
  const same = (a, b) => String(a).toLowerCase() === String(b).toLowerCase();

  test('install-launchers.ps1 creates the Start menu and desktop shortcuts', () => {
    const menu = path.join(tmp, 'menu', 'PRE');
    const desk = path.join(tmp, 'desk');
    fs.mkdirSync(desk, { recursive: true });
    const r = ps(['-File', installer, '-StartMenuDir', menu, '-DesktopDir', desk]);
    expect(r.stderr).toBe('');
    expect(r.status).toBe(0);
    expect(r.stdout).toContain('PRE and PRE Terminal -> Start menu');
    expect(fs.readdirSync(menu).sort()).toEqual(['PRE Terminal.lnk', 'PRE.lnk']);
    expect(fs.readdirSync(desk)).toEqual(['PRE.lnk']);

    for (const file of [path.join(menu, 'PRE.lnk'), path.join(desk, 'PRE.lnk')]) {
      const gui = readLink(file);
      expect(path.win32.basename(gui.target).toLowerCase()).toBe('powershell.exe');
      expect(gui.args).toBe(`-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "${path.join(WEB, 'launchers', 'pre-app.ps1')}"`);
      expect(same(gui.icon, `${path.join(ICON_DIR, 'pre.ico')},0`)).toBe(true);
      expect(same(gui.dir, ROOT)).toBe(true);
      expect(gui.style).toBe('7');
      expect(gui.about).toContain('switch to its window');
    }

    const term = readLink(path.join(menu, 'PRE Terminal.lnk'));
    expect(same(term.target, process.env.ComSpec || 'cmd.exe')).toBe(true);
    expect(term.args).toBe(`/c ""${path.join(ROOT, 'PRE CLI.cmd')}""`);
    expect(same(term.icon, `${path.join(ICON_DIR, 'pre-terminal.ico')},0`)).toBe(true);
    expect(term.style).toBe('1');
  }, 130000);

  test('-NoDesktop leaves the desktop alone; -Uninstall removes what was made', () => {
    const menu = path.join(tmp, 'menu2', 'PRE');
    const desk = path.join(tmp, 'desk2');
    fs.mkdirSync(desk, { recursive: true });
    fs.writeFileSync(path.join(desk, 'Other.lnk'), 'not ours');
    const r = ps(['-File', installer, '-StartMenuDir', menu, '-DesktopDir', desk, '-NoDesktop', '-Quiet']);
    expect(r.status).toBe(0);
    expect(r.stdout.trim()).toBe('');
    expect(fs.readdirSync(desk)).toEqual(['Other.lnk']);
    expect(fs.readdirSync(menu).sort()).toEqual(['PRE Terminal.lnk', 'PRE.lnk']);

    expect(ps(['-File', installer, '-StartMenuDir', menu, '-DesktopDir', desk, '-Uninstall', '-Quiet']).status).toBe(0);
    expect(fs.existsSync(menu)).toBe(false);
    expect(fs.readdirSync(desk)).toEqual(['Other.lnk']);
  }, 130000);

  test('Windows reads both .ico files, at the sizes it shows them', () => {
    // Through LoadImage, the loader Explorer and the Start menu use. (.NET's
    // Icon class cannot be asked for the 256 px picture: it reads the size
    // byte 0, which the format uses for 256, as zero.)
    const loader = [
      "Add-Type @'",
      'using System;',
      'using System.Runtime.InteropServices;',
      'public static class PreIconLoad {',
      '  [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]',
      '  static extern IntPtr LoadImage(IntPtr hinst, string name, uint type, int cx, int cy, uint flags);',
      '  [DllImport("user32.dll")] static extern bool DestroyIcon(IntPtr h);',
      '  [DllImport("user32.dll")] static extern bool GetIconInfo(IntPtr h, out ICONINFO info);',
      '  [DllImport("gdi32.dll")] static extern int GetObject(IntPtr h, int size, out BITMAP bm);',
      '  [DllImport("gdi32.dll")] static extern bool DeleteObject(IntPtr h);',
      '  [StructLayout(LayoutKind.Sequential)] struct ICONINFO { public bool fIcon; public int x; public int y; public IntPtr hbmMask; public IntPtr hbmColor; }',
      '  [StructLayout(LayoutKind.Sequential)] struct BITMAP { public int bmType; public int bmWidth; public int bmHeight; public int bmWidthBytes; public ushort bmPlanes; public ushort bmBitsPixel; public IntPtr bmBits; }',
      '  public static string Size(string path, int size) {',
      '    IntPtr h = LoadImage(IntPtr.Zero, path, 1, size, size, 0x10); // IMAGE_ICON, LR_LOADFROMFILE',
      '    if (h == IntPtr.Zero) return "not loaded (error " + Marshal.GetLastWin32Error() + ")";',
      '    try {',
      '      ICONINFO info;',
      '      if (!GetIconInfo(h, out info)) return "no icon info";',
      '      BITMAP bm = new BITMAP();',
      '      if (info.hbmColor != IntPtr.Zero) GetObject(info.hbmColor, Marshal.SizeOf(typeof(BITMAP)), out bm);',
      '      if (info.hbmColor != IntPtr.Zero) DeleteObject(info.hbmColor);',
      '      if (info.hbmMask != IntPtr.Zero) DeleteObject(info.hbmMask);',
      '      return bm.bmWidth + "x" + bm.bmHeight;',
      '    } finally { DestroyIcon(h); }',
      '  }',
      '}',
      "'@",
    ];
    const lines = [];
    const expected = [];
    for (const name of ['pre.ico', 'pre-terminal.ico']) {
      for (const size of [16, 32, 48, 256]) {
        lines.push(`'${name} ${size} ' + [PreIconLoad]::Size(${q(path.join(ICON_DIR, name))}, ${size})`);
        expected.push(`${name} ${size} ${size}x${size}`);
      }
    }
    const r = psCommand(["$ErrorActionPreference = 'Stop'", ...loader, ...lines].join('\r\n'));
    expect(psErrors(r)).toBe('');
    expect(r.stdout.trim().split(/\r?\n/)).toEqual(expected);
  }, 130000);

  test('the focus script runs to its end and finds no window when none is open', () => {
    const profile = path.join(tmp, 'no-such-profile', '.pre', 'app-window');
    // with errors stopping the script, so a command that cannot be loaded shows
    const strict = launcher.windowsFocusScript(profile, 'msedge.exe').replace("'SilentlyContinue'", "'Stop'");
    const r = psCommand(strict);
    expect(psErrors(r)).toBe('');
    expect(r.stdout.trim()).toBe('none');
    expect(r.status).toBe(0);

    // and through the launcher itself, with a home nobody has a window for
    launcher._deps.home = () => path.join(tmp, 'no-such-profile');
    expect(launcher.focusAppWindow('C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe')).toBe('none');
  }, 130000);

  test('the launcher never hands PowerShell 7\'s module folders to Windows PowerShell', () => {
    const env = launcher.powershellEnv();
    expect(Object.keys(env).filter((k) => /^psmodulepath$/i.test(k))).toEqual([]);
    expect(Object.keys(env).length).toBeGreaterThan(3);
  });
});
