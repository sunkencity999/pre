// The helper's command line (pre-host-bridge) and how it is started at login
// on macOS, Linux and Windows. Machine access goes through `_deps`, so each
// system's decisions are checked here whichever one runs the test.

const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const { spawnSync } = require('child_process');
const express = require('express');
const cli = require('../src/host-bridge-cli');
const service = require('../src/host-bridge-service');
const proto = require('../src/host-bridge-proto');

const ENTRY = path.join(__dirname, '..', 'pre-host-bridge.js');
const ENV = ['PRE_HOST_BRIDGE_TOKEN', 'PRE_HOST_BRIDGE_URL', 'PRE_HOST_BRIDGE_CONFIG', 'PRE_HOST_BRIDGE_TOKEN_FILE', 'PRE_DESKTOP', 'PRE_IN_CONTAINER'];
const saved = {};
const realDeps = { ...service._deps };
let dir;

function io() {
  const out = [];
  const err = [];
  return { out: (s) => out.push(s), err: (s) => err.push(s), lines: out, errors: err, text: () => out.join('\n'), errText: () => err.join('\n') };
}

beforeEach(() => {
  for (const k of ENV) { saved[k] = process.env[k]; delete process.env[k]; }
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-hb-cli-'));
  // Settings, token and pid file of this test live in its own folder.
  process.env.PRE_HOST_BRIDGE_CONFIG = path.join(dir, 'host-bridge.json');
  process.env.PRE_HOST_BRIDGE_TOKEN_FILE = path.join(dir, 'server-token');
  Object.assign(service._deps, realDeps, { home: () => dir, env: { APPDATA: path.join(dir, 'AppData', 'Roaming') } });
});

afterEach(() => {
  Object.assign(service._deps, realDeps);
  for (const k of ENV) { if (saved[k] === undefined) delete process.env[k]; else process.env[k] = saved[k]; }
  fs.rmSync(dir, { recursive: true, force: true });
});

describe('arguments', () => {
  test('modes, options and their values', () => {
    expect(cli.parseArgs([])).toMatchObject({ mode: 'run' });
    expect(cli.parseArgs(['--check', '--json'])).toMatchObject({ mode: 'check', flags: { json: true } });
    expect(cli.parseArgs(['--install', '--url', 'http://127.0.0.1:7749', '--token-file', '/x/t'])).toMatchObject({ mode: 'install', url: 'http://127.0.0.1:7749', tokenFile: '/x/t' });
    expect(cli.parseArgs(['--status'])).toMatchObject({ mode: 'status' });
    expect(cli.parseArgs(['--quiet', '--replace'])).toMatchObject({ mode: 'run', flags: { quiet: true, replace: true } });
  });

  test('an unknown argument and a missing value are errors, not guesses', () => {
    expect(cli.parseArgs(['--token', 'abc']).error).toMatch(/unknown argument: --token/);
    expect(cli.parseArgs(['--url']).error).toMatch(/--url needs a value/);
    expect(cli.parseArgs(['--url', '--check']).error).toMatch(/--url needs a value/);
  });

  test('there is no way to pass the token as an argument', () => {
    expect(cli.usage()).not.toMatch(/--token\s/);
    expect(cli.usage()).toMatch(/--token-file FILE/);
    expect(cli.usage()).toMatch(/never|only its owner|PRE_HOST_BRIDGE_TOKEN/);
  });

  test('the command itself: --help exits 0, nonsense exits 2', () => {
    const help = spawnSync(process.execPath, [ENTRY, '--help'], { encoding: 'utf-8' });
    expect(help.status).toBe(0);
    expect(help.stdout).toMatch(/pre-host-bridge — lets a PRE that runs in a container/);
    const bad = spawnSync(process.execPath, [ENTRY, '--nonsense'], { encoding: 'utf-8' });
    expect(bad.status).toBe(2);
    expect(bad.stderr).toMatch(/unknown argument: --nonsense/);
  });

  test('the helper needs nothing from node_modules', () => {
    // It runs on the user's computer from a bare checkout (a deck's staged copy).
    const seen = new Set();
    const walk = (file) => {
      if (seen.has(file)) return;
      seen.add(file);
      const src = fs.readFileSync(file, 'utf-8');
      for (const m of src.matchAll(/require\((['"])([^'"]+)\1\)/g)) {
        const name = m[2];
        if (name.startsWith('.')) {
          const target = require.resolve(path.resolve(path.dirname(file), name));
          if (target.endsWith('.js')) walk(target);
        } else {
          expect(require('module').builtinModules).toContain(name.replace(/^node:/, ''));
        }
      }
    };
    walk(path.join(__dirname, '..', 'src', 'host-bridge-cli.js'));
    // server-side files stay out of it
    const names = [...seen].map((f) => path.basename(f));
    expect(names).toEqual(expect.arrayContaining(['host-bridge-agent.js', 'host-bridge-proto.js', 'host-bridge-service.js', 'desktop-local.js', 'computer.js', 'system.js', 'platform.js']));
    expect(names).not.toContain('host-bridge.js');
    expect(names).not.toContain('tools.js');
  });
});

describe('--setup', () => {
  test('makes a token where there is none, readable by its owner only, and never prints it', async () => {
    const out = io();
    expect(await cli.main(['--setup', '--url', 'http://127.0.0.1:7749'], out)).toBe(0);
    const file = process.env.PRE_HOST_BRIDGE_CONFIG;
    const cfg = JSON.parse(fs.readFileSync(file, 'utf-8'));
    expect(cfg.url).toBe('http://127.0.0.1:7749');
    expect(proto.validToken(cfg.token)).toBe(true);
    expect(out.text()).not.toContain(cfg.token);
    expect(out.text()).toMatch(/A new token was made/);
    if (process.platform !== 'win32') expect(fs.statSync(file).mode & 0o777).toBe(0o600);
  });

  test('--token-file: the token lives in that one file, which both ends can read', async () => {
    const tokenFile = path.join(dir, 'deck-data', 'host-bridge-token');
    const out = io();
    expect(await cli.main(['--setup', '--url', 'http://localhost:7749', '--token-file', tokenFile], out)).toBe(0);
    const token = fs.readFileSync(tokenFile, 'utf-8').trim();
    expect(proto.validToken(token)).toBe(true);
    if (process.platform !== 'win32') expect(fs.statSync(tokenFile).mode & 0o777).toBe(0o600);
    const cfg = JSON.parse(fs.readFileSync(process.env.PRE_HOST_BRIDGE_CONFIG, 'utf-8'));
    expect(cfg).toEqual({ url: 'http://localhost:7749', tokenFile });
    expect(out.text()).not.toContain(token);
    expect(cli.loadSettings(cli.parseArgs([])).token).toBe(token);
  });

  test('run again it keeps the token it has', async () => {
    const tokenFile = path.join(dir, 'token');
    await cli.main(['--setup', '--token-file', tokenFile], io());
    const before = fs.readFileSync(tokenFile, 'utf-8');
    const out = io();
    await cli.main(['--setup', '--url', 'http://127.0.0.1:7760', '--token-file', tokenFile], out);
    expect(fs.readFileSync(tokenFile, 'utf-8')).toBe(before);
    expect(out.text()).toMatch(/Token: kept/);
    expect(JSON.parse(fs.readFileSync(process.env.PRE_HOST_BRIDGE_CONFIG, 'utf-8')).url).toBe('http://127.0.0.1:7760');
  });

  test('an address that is not this computer, over plain http, is refused', async () => {
    const out = io();
    expect(await cli.main(['--setup', '--url', 'http://10.0.0.5:7749'], out)).toBe(2);
    expect(out.errText()).toMatch(/not this computer/);
    expect(fs.existsSync(process.env.PRE_HOST_BRIDGE_CONFIG)).toBe(false);
  });
});

describe('settings', () => {
  test('order: the environment, then the settings file, then the server\'s own token file', () => {
    const args = cli.parseArgs([]);
    expect(cli.loadSettings(args)).toMatchObject({ url: cli.DEFAULT_URL, token: '' });

    fs.writeFileSync(process.env.PRE_HOST_BRIDGE_TOKEN_FILE, `${'c'.repeat(64)}\n`);
    expect(cli.loadSettings(args).token).toBe('c'.repeat(64));

    fs.writeFileSync(process.env.PRE_HOST_BRIDGE_CONFIG, JSON.stringify({ url: 'http://127.0.0.1:8000', token: 'b'.repeat(64), tools: ['screenshot'] }));
    expect(cli.loadSettings(args)).toMatchObject({ url: 'http://127.0.0.1:8000', token: 'b'.repeat(64), tools: ['screenshot'] });

    expect(cli.loadSettings(args, { PRE_HOST_BRIDGE_TOKEN: 'a'.repeat(64), PRE_HOST_BRIDGE_URL: 'http://127.0.0.1:9000' })).toMatchObject({ url: 'http://127.0.0.1:9000', token: 'a'.repeat(64) });
    expect(cli.loadSettings(cli.parseArgs(['--url', 'http://localhost:1']), { PRE_HOST_BRIDGE_URL: 'http://127.0.0.1:9000' }).url).toBe('http://localhost:1');
  });

  test('a token that is too short counts as none', () => {
    fs.writeFileSync(process.env.PRE_HOST_BRIDGE_CONFIG, JSON.stringify({ token: 'tiny' }));
    expect(cli.loadSettings(cli.parseArgs([])).token).toBe('');
  });

  test('without a token the helper says how to set it up, and exits 1', async () => {
    const out = io();
    expect(await cli.main([], out)).toBe(1);
    expect(out.errText()).toMatch(/not set up yet/);
    expect(out.errText()).toMatch(/--setup/);
  });
});

describe('--check: what this computer can offer, in the words of its system', () => {
  const described = (over = {}) => ({
    os: 'macos', label: 'macOS 15.5', session: { ok: true, reason: '' },
    computer: { available: true, elementControl: true }, tools: [], ...over,
  });
  const facts = (over = {}) => ({ os: 'macos', label: 'macOS 15.5', node: 'v22.0.0', nodePath: '/opt/homebrew/Cellar/node/22/bin/node', described: described(), permissions: { accessibility: true, screenRecording: true }, ...over });

  test('macOS, everything allowed: ready, nothing to do', () => {
    const r = cli.checkReport(facts());
    expect(r.ready).toBe(true);
    expect(r.todo).toEqual([]);
    expect(r.lines.join('\n')).toMatch(/Accessibility:\s+allowed/);
    expect(r.lines.join('\n')).toMatch(/by their own buttons, fields and menus/);
  });

  test('macOS without the two permissions: where to grant them, and to which program', () => {
    const r = cli.checkReport(facts({ permissions: { accessibility: false, screenRecording: false } }));
    expect(r.ready).toBe(false);
    const todo = r.todo.join('\n');
    expect(todo).toMatch(/Privacy & Security → Accessibility/);
    expect(todo).toMatch(/Privacy & Security → Screen Recording/);
    expect(todo).toMatch(/Started at login \(--install\) that is Node itself: \/opt\/homebrew\/Cellar\/node\/22\/bin\/node/);
    expect(todo).toMatch(/Started from a terminal it is the terminal app/);
  });

  test('macOS without the command line tools: how to get them', () => {
    const r = cli.checkReport(facts({ described: described({ computer: { available: false, reason: 'the Xcode command line tools are missing (run: xcode-select --install)' } }), permissions: { accessibility: null, screenRecording: null } }));
    expect(r.ready).toBe(false);
    expect(r.todo.join('\n')).toMatch(/xcode-select --install/);
  });

  test('Linux: each missing program, and one command for this distribution', () => {
    const linux = (pm, programs, atspi) => cli.checkReport(facts({
      os: 'linux', label: 'Debian GNU/Linux 12 (X11)', permissions: null, packageManager: pm, programs, atspi,
      described: described({ os: 'linux', label: 'Debian GNU/Linux 12 (X11)', computer: { available: false, reason: 'neither way of operating apps is installed' } }),
    }));
    const apt = linux('apt', { xdotool: false, scrot: false, wmctrl: true, xclip: true, 'notify-send': false }, false);
    expect(apt.ready).toBe(false);
    expect(apt.todo.join('\n')).toMatch(/sudo apt install xdotool scrot libnotify-bin python3-gi gir1\.2-atspi-2\.0 at-spi2-core/);
    expect(apt.lines.join('\n')).toMatch(/wmctrl:\s+yes/);
    expect(apt.lines.join('\n')).toMatch(/xdotool:\s+missing \(pointer and keyboard\)/);

    const dnf = linux('dnf', { xdotool: true, scrot: true, wmctrl: true, xclip: true, 'notify-send': false }, false);
    expect(dnf.todo.join('\n')).toMatch(/sudo dnf install libnotify python3-gobject at-spi2-core/);
    expect(dnf.todo.join('\n')).toMatch(/package names can differ/);

    const pacman = linux('pacman', { xdotool: false, scrot: true, wmctrl: true, xclip: true, 'notify-send': true }, true);
    expect(pacman.todo.join('\n')).toMatch(/sudo pacman -S xdotool/);
  });

  test('Linux, all there: ready', () => {
    const r = cli.checkReport(facts({
      os: 'linux', label: 'Ubuntu 24.04 (X11)', permissions: null, packageManager: 'apt', atspi: true,
      programs: { xdotool: true, scrot: true, wmctrl: true, xclip: true, 'notify-send': true },
      described: described({ os: 'linux', label: 'Ubuntu 24.04 (X11)' }),
    }));
    expect(r.ready).toBe(true);
    expect(r.todo).toEqual([]);
  });

  test('Linux on Wayland: what works there and how to get the rest', () => {
    const r = cli.checkReport(facts({
      os: 'linux', label: 'Fedora Linux 41 (Wayland)', permissions: null, packageManager: 'dnf', atspi: true,
      programs: { xdotool: true, scrot: true, wmctrl: true, xclip: true, 'notify-send': true },
      described: described({ os: 'linux', label: 'Fedora Linux 41 (Wayland)' }),
    }));
    expect(r.todo.join('\n')).toMatch(/Wayland session: xdotool and scrot cannot/);
    expect(r.todo.join('\n')).toMatch(/"Xorg" \/ "X11" at the login screen/);
  });

  test('Linux with no screen: not ready, and why', () => {
    const r = cli.checkReport(facts({
      os: 'linux', label: 'Debian GNU/Linux 12', permissions: null,
      described: described({ os: 'linux', session: { ok: false, reason: 'this machine has no screen session (neither DISPLAY nor WAYLAND_DISPLAY is set)' }, computer: { available: false } }),
    }));
    expect(r.ready).toBe(false);
    expect(r.lines.join('\n')).toMatch(/Screen:\s+none: this machine has no screen session/);
    expect(r.todo.join('\n')).toMatch(/inside your desktop session/);
  });

  test('Windows: nothing to install, and the note about administrator apps', () => {
    const r = cli.checkReport(facts({ os: 'windows', label: 'Windows 11 Pro', permissions: null, described: described({ os: 'windows', label: 'Windows 11 Pro' }) }));
    expect(r.ready).toBe(true);
    expect(r.lines.join('\n')).toMatch(/Nothing to install/);
    expect(r.lines.join('\n')).toMatch(/runs as administrator/);
  });

  test('--check --json prints one line a script can read; exit says ready or not', async () => {
    const local = { describe: () => described({ os: 'linux', label: 'Debian 12', session: { ok: false, reason: 'no screen' }, computer: { available: false, reason: 'no screen' } }), permissions: async () => ({ accessibility: null, screenRecording: null }) };
    const out = io();
    out.local = local;
    expect(await cli.main(['--check', '--json'], out)).toBe(1);
    expect(JSON.parse(out.lines[0])).toMatchObject({ ready: false, os: 'linux', computer: 'none' });
  });
});

describe('started at login, the way each system starts a session program', () => {
  const command = ['/usr/local/bin/node', '/opt/pre web/pre-host-bridge.js', '--quiet'];

  test('macOS: a LaunchAgent limited to the graphical session', () => {
    service._deps.platform = 'darwin';
    const item = service.loginItem(command);
    expect(item.file).toBe(path.join(dir, 'Library', 'LaunchAgents', 'com.pre.host-bridge.plist'));
    expect(item.text).toMatch(/<key>Label<\/key><string>com\.pre\.host-bridge<\/string>/);
    expect(item.text).toMatch(/<string>\/usr\/local\/bin\/node<\/string>\s*<string>\/opt\/pre web\/pre-host-bridge\.js<\/string>\s*<string>--quiet<\/string>/);
    expect(item.text).toMatch(/<key>LimitLoadToSessionType<\/key><string>Aqua<\/string>/);
    expect(item.text).toMatch(/<key>RunAtLoad<\/key><true\/>/);
    // A helper that leaves on purpose ("already running", asked to stop) is not restarted in a loop.
    expect(item.text).toMatch(/<key>KeepAlive<\/key><dict><key>SuccessfulExit<\/key><false\/><\/dict>/);
    expect(item.text).toMatch(/<key>PATH<\/key><string>\/usr\/local\/bin:\/opt\/homebrew\/bin:\/usr\/bin:\/bin:\/usr\/sbin:\/sbin<\/string>/);
    expect(item.text).toContain(path.join(dir, '.pre', 'logs', 'host-bridge.log'));
  });

  test('macOS: a path with & or < is still valid XML', () => {
    service._deps.platform = 'darwin';
    const item = service.loginItem(['/n&d/node', '/a<b>/x.js']);
    expect(item.text).toContain('<string>/n&amp;d/node</string>');
    expect(item.text).toContain('<string>/a&lt;b&gt;/x.js</string>');
  });

  test('Linux: an XDG autostart entry, so it starts inside the desktop session', () => {
    service._deps.platform = 'linux';
    const item = service.loginItem(command);
    expect(item.file).toBe(path.join(dir, '.config', 'autostart', 'pre-host-bridge.desktop'));
    expect(item.text).toMatch(/^\[Desktop Entry\]\nType=Application\nName=PRE Host Bridge\n/);
    expect(item.text).toContain('Exec="/usr/local/bin/node" "/opt/pre web/pre-host-bridge.js" "--quiet"');
    expect(item.text).toMatch(/Terminal=false/);
  });

  test('Linux: XDG_CONFIG_HOME is honoured, and awkward characters are escaped for Exec', () => {
    service._deps.platform = 'linux';
    service._deps.env = { XDG_CONFIG_HOME: path.join(dir, 'cfg') };
    expect(service.loginItem(command).file).toBe(path.join(dir, 'cfg', 'autostart', 'pre-host-bridge.desktop'));
    expect(service.desktopExecArg('/a "b" $c `d` 100%')).toBe('"/a \\\\"b\\\\" \\\\$c \\\\`d\\\\` 100%%"');
  });

  test('Windows: a script in the Startup folder that opens no console window', () => {
    service._deps.platform = 'win32';
    const item = service.loginItem(['C:\\Program Files\\nodejs\\node.exe', 'C:\\Users\\Zoë\\pre\\web\\pre-host-bridge.js', '--quiet']);
    expect(item.file).toBe(path.join(dir, 'AppData', 'Roaming', 'Microsoft', 'Windows', 'Start Menu', 'Programs', 'Startup', 'PRE Host Bridge.vbs'));
    expect(item.encoding).toBe('utf16le');
    expect(item.text.charCodeAt(0)).toBe(0xfeff);       // so a name outside ASCII survives
    expect(item.text).toContain('sh.Run """C:\\Program Files\\nodejs\\node.exe"" ""C:\\Users\\Zoë\\pre\\web\\pre-host-bridge.js"" ""--quiet""", 0, False');
    expect(item.text).toMatch(/\r\n/);
  });

  test('install writes the item and starts the helper; uninstall stops it and removes the item', async () => {
    for (const platform of ['darwin', 'linux', 'win32']) {
      const ran = [];
      const spawned = [];
      Object.assign(service._deps, {
        platform,
        uid: () => 501,
        exec: (cmd, args) => { ran.push([cmd, ...args].join(' ')); return ''; },
        spawnDetached: (cmd, args, log) => { spawned.push({ cmd, args, log }); return 4242; },
        sleep: async () => {},
      });
      const r = await service.install(command);
      expect(fs.existsSync(r.file)).toBe(true);
      expect(service.isInstalled()).toBe(true);
      expect(r.started).toBe(true);
      if (platform === 'darwin') {
        expect(ran).toEqual([`launchctl bootout gui/501/com.pre.host-bridge`, `launchctl bootstrap gui/501 ${r.file}`]);
        expect(spawned).toEqual([]);
      } else {
        expect(ran).toEqual([]);
        expect(spawned).toEqual([{ cmd: command[0], args: command.slice(1), log: path.join(dir, '.pre', 'logs', 'host-bridge.log') }]);
      }
      const gone = await service.uninstall();
      expect(gone).toEqual({ removed: true, stopped: true });
      expect(service.isInstalled()).toBe(false);
    }
  });

  test('macOS: when bootstrap is refused the older load is tried', async () => {
    const ran = [];
    Object.assign(service._deps, {
      platform: 'darwin', uid: () => 501, sleep: async () => {},
      exec: (cmd, args) => { ran.push(args[0]); if (args[0] === 'bootstrap' || args[0] === 'bootout') throw new Error('refused'); return ''; },
    });
    const r = await service.install(command);
    expect(ran).toEqual(['bootout', 'bootstrap', 'load']);
    expect(r.started).toBe(true);
  });

  test('--install from a shell with no screen writes the login item and does not claim to have started', async () => {
    const spawned = [];
    Object.assign(service._deps, { platform: 'linux', sleep: async () => {}, spawnDetached: (...a) => { spawned.push(a); return 4242; } });
    const out = io();
    out.local = { describe: () => ({ session: { ok: false, reason: 'this machine has no screen session (neither DISPLAY nor WAYLAND_DISPLAY is set)' } }) };
    expect(await cli.main(['--install', '--url', 'http://127.0.0.1:7749'], out)).toBe(0);
    expect(spawned).toEqual([]);
    expect(out.text()).toMatch(/Not started now — this machine has no screen session/);
    expect(out.text()).toMatch(/starts when you next log in to the desktop/);
    expect(out.text()).not.toMatch(/^Started\.$/m);
    expect(fs.existsSync(service.files().item)).toBe(true);
  });

  test('--install inside a desktop session starts the helper now', async () => {
    const spawned = [];
    Object.assign(service._deps, { platform: 'linux', sleep: async () => {}, spawnDetached: (...a) => { spawned.push(a); return 4242; } });
    const out = io();
    out.local = { describe: () => ({ session: { ok: true, reason: '' } }) };
    expect(await cli.main(['--install', '--url', 'http://127.0.0.1:7749'], out)).toBe(0);
    expect(spawned).toHaveLength(1);
    expect(spawned[0][1]).toEqual(expect.arrayContaining(['--quiet']));
    expect(out.text()).toMatch(/^Started\.$/m);
  });

  test('--install --no-start through the command line: settings, token and login item in one go', async () => {
    Object.assign(service._deps, { platform: 'linux', sleep: async () => {} });
    const tokenFile = path.join(dir, 'data', 'host-bridge-token');
    const out = io();
    expect(await cli.main(['--install', '--no-start', '--url', 'http://127.0.0.1:7749', '--token-file', tokenFile], out)).toBe(0);
    const token = fs.readFileSync(tokenFile, 'utf-8').trim();
    expect(out.text()).not.toContain(token);
    expect(out.text()).toMatch(/Starts at login: .*pre-host-bridge\.desktop/);
    const entry = fs.readFileSync(service.files().item, 'utf-8');
    // The entry quotes its arguments the desktop-entry way, which doubles a
    // backslash: on a Windows runner node's own path is full of them.
    expect(entry).toContain(`Exec=${service.desktopExecArg(process.execPath)} `);
    expect(entry).toContain('pre-host-bridge.js" "--quiet"');
  });
});

describe('one helper at a time, stopped by asking', () => {
  test('a pid file from before this boot names nobody', () => {
    service.claim(process.pid, 'n1');
    expect(service.running()).toMatchObject({ pid: process.pid, nonce: 'n1' });
    // The machine restarted since: uptime is shorter than the file's age.
    service._deps.uptimeMs = () => 1000;
    service._deps.now = () => Date.now() + 60 * 60 * 1000;
    expect(service.running()).toBeNull();
  });

  test('a pid file whose process is gone names nobody', () => {
    service.claim(process.pid, 'n1');
    service._deps.alive = () => false;
    expect(service.running()).toBeNull();
  });

  test('stop removes the pid file and waits for the helper to leave; it never kills', async () => {
    service._deps.platform = 'linux';
    service.claim(12345, 'n1');
    let alive = true;
    let waits = 0;
    const kill = jest.spyOn(process, 'kill');
    Object.assign(service._deps, {
      alive: () => alive,
      sleep: async () => { waits += 1; if (waits === 3) alive = false; },
    });
    expect(await service.stop()).toBe(true);
    expect(fs.existsSync(service.files().pid)).toBe(false);
    expect(waits).toBe(3);
    expect(kill).not.toHaveBeenCalled();
    kill.mockRestore();
  });

  test('the helper sees that its pid file was taken or removed', () => {
    service.claim(process.pid, 'mine');
    expect(service.stillOurs('mine')).toBe(true);
    service.claim(999, 'theirs');
    expect(service.stillOurs('mine')).toBe(false);
    service.release('mine');                      // not ours: left alone
    expect(fs.existsSync(service.files().pid)).toBe(true);
    service.release('theirs');
    expect(fs.existsSync(service.files().pid)).toBe(false);
    expect(service.stillOurs('theirs')).toBe(false);
  });
});

describe('the helper as a whole, through its command line', () => {
  const TOKEN = proto.newToken();
  let hub;
  let server;
  let url;

  const local = () => ({
    describe: () => ({ os: 'linux', label: 'Debian 12 (X11)', container: false, session: { ok: true, reason: '' }, tools: ['screenshot', 'window_list'], computer: { available: false, reason: 'neither way of operating apps is installed' } }),
    permissions: async () => ({ accessibility: null, screenRecording: null }),
    run: async (tool) => `ran ${tool}`,
    reset: () => {}, turnDone: () => {}, recordable: (a) => a, warmup: async () => true,
  });

  beforeEach(async () => {
    process.env.PRE_HOST_BRIDGE_TOKEN = TOKEN;
    process.env.PRE_DESKTOP = '0';
    process.env.PRE_IN_CONTAINER = '1';
    hub = require('../src/host-bridge');
    hub._reset();
    require('../src/desktop')._forget();
    jest.spyOn(console, 'log').mockImplementation(() => {});
    const app = express();
    app.use('/host-bridge', hub.router());
    app.get('/api/status', (_req, res) => res.json({ desktop: require('../src/desktop').status() }));
    server = http.createServer(app);
    await new Promise((r) => server.listen(0, '127.0.0.1', r));
    url = `http://127.0.0.1:${server.address().port}`;
  });

  afterEach(async () => {
    hub._reset();
    require('../src/desktop')._forget();
    if (typeof server.closeAllConnections === 'function') server.closeAllConnections();
    await new Promise((r) => server.close(r));
    jest.restoreAllMocks();
  });

  const until = async (fn, ms = 8000) => { const t = Date.now(); while (!fn()) { if (Date.now() - t > ms) throw new Error('timed out'); await new Promise((r) => setTimeout(r, 20)); } };

  test('it attaches, serves a call, shows up in --status, and leaves when its pid file is removed', async () => {
    const out = io();
    out.local = local();
    const running = cli.main(['--url', url], out);
    await until(() => hub.connected());
    expect(await hub.call('window_list', {})).toBe('ran window_list');
    expect(service.running()).toMatchObject({ pid: process.pid });

    const st = io();
    expect(await cli.main(['--status', '--url', url], st)).toBe(0);
    expect(st.text()).toMatch(/Set up:\s+yes — server http:\/\/127\.0\.0\.1/);
    expect(st.text()).toMatch(/Helper:\s+running/);
    expect(st.text()).toMatch(/Server:\s+connected — it sees this computer as Debian 12 \(X11\); computer tool: none/);

    // The log names tools and timings, never what they returned.
    expect(out.text()).toMatch(/window_list: done in/);
    expect(out.text()).not.toMatch(/ran window_list/);

    fs.unlinkSync(service.files().pid);          // what --stop does
    expect(await running).toBe(0);
    await until(() => !hub.connected());
    expect(out.text()).toMatch(/asked to stop/);
  }, 20000);

  test('--check on macOS reports the permissions of the helper that is attached, not of this terminal', async () => {
    // The terminal that runs --check is allowed everything; the helper that
    // started at login (another program, to macOS) is not.
    const mac = (perms) => ({
      ...local(),
      describe: () => ({ os: 'macos', label: 'macOS 15.5', container: false, session: { ok: true, reason: '' }, tools: ['screenshot'], computer: { available: true, elementControl: true, tool: null, prompt: '' } }),
      permissions: async () => perms,
    });
    const helper = io();
    helper.local = mac({ accessibility: false, screenRecording: false });
    const running = cli.main(['--url', url], helper);
    await until(() => hub.connected());

    const here = io();
    here.local = mac({ accessibility: true, screenRecording: true });
    expect(await cli.main(['--check', '--url', url], here)).toBe(1);
    expect(here.text()).toMatch(/Accessibility:\s+NOT allowed/);
    expect(here.text()).toMatch(/Screen Recording:\s+NOT allowed/);
    expect(here.text()).toMatch(/As the helper that is running reports them/);
    expect(here.text()).toMatch(/Privacy & Security → Accessibility/);

    const json = io();
    json.local = mac({ accessibility: true, screenRecording: true });
    expect(await cli.main(['--check', '--json', '--url', url], json)).toBe(1);
    expect(JSON.parse(json.lines[0])).toMatchObject({ ready: false, permissionsFrom: 'helper', permissions: { accessibility: false, screenRecording: false } });

    fs.unlinkSync(service.files().pid);
    expect(await running).toBe(0);
    await until(() => !hub.connected());

    // With no helper running, it can only speak for itself — and says so.
    const alone = io();
    alone.local = mac({ accessibility: true, screenRecording: true });
    expect(await cli.main(['--check', '--url', url], alone)).toBe(0);
    expect(alone.text()).toMatch(/Checked as started from here/);
  }, 20000);

  test('--status when nothing is attached: exit 1 and what is missing', async () => {
    const st = io();
    expect(await cli.main(['--status', '--url', url], st)).toBe(1);
    expect(st.text()).toMatch(/Helper:\s+not running/);
    expect(st.text()).toMatch(/Server:\s+answers and expects a helper, but none is attached/);
    expect(st.text()).toMatch(/Starts at login:\s+no/);
  });

  test('--status against nothing: says nothing answers', async () => {
    const st = io();
    expect(await cli.main(['--status', '--url', 'http://127.0.0.1:9'], st)).toBe(1);
    expect(st.text()).toMatch(/Server:\s+no answer from http:\/\/127\.0\.0\.1:9/);
  });

  test('a session with no screen has nothing to share: exit 1 with the reason', async () => {
    const out = io();
    out.local = { ...local(), describe: () => ({ os: 'linux', label: 'Debian 12', session: { ok: false, reason: 'this machine has no screen session' }, tools: [], computer: { available: false, reason: '' } }) };
    expect(await cli.main(['--url', url], out)).toBe(1);
    expect(out.errText()).toMatch(/no screen to share: this machine has no screen session/);
    expect(hub.connected()).toBe(false);
  });

  test('a second helper does not fight the first', async () => {
    service.claim(process.pid + 1, 'other');
    service._deps.alive = () => true;
    const out = io();
    out.local = local();
    expect(await cli.main(['--url', url], out)).toBe(0);
    expect(out.text()).toMatch(/a helper is already running/);
    expect(hub.connected()).toBe(false);
  });
});
