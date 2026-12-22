// PRE — host bridge: starting the helper at login, and stopping it
//
// The helper has to run in the user's own desktop session, so it is started
// the way each system starts a session program:
//
//   macOS    a LaunchAgent (~/Library/LaunchAgents/com.pre.host-bridge.plist),
//            limited to the graphical session
//   Linux    an XDG autostart entry (~/.config/autostart/pre-host-bridge.desktop):
//            the desktop environment starts it inside the session, with the
//            display and session bus it needs
//   Windows  a script in the Startup folder (PRE Host Bridge.vbs) that starts
//            it without a console window
//
// A running helper holds ~/.pre/host-bridge.pid and watches it: removing the
// file is how it is asked to stop, so nothing here ever kills a process by
// number. Every machine access goes through `_deps`, so the three systems'
// decisions can be tested on any one of them.

const fs = require('fs');
const os = require('os');
const path = require('path');
const childProcess = require('child_process');

const LABEL = 'com.pre.host-bridge';

const _deps = {
  platform: process.platform,
  home: () => os.homedir(),
  env: process.env,
  uid: () => (typeof process.getuid === 'function' ? process.getuid() : 0),
  exists: (f) => fs.existsSync(f),
  read: (f) => fs.readFileSync(f, 'utf-8'),
  write: (f, text, opts) => { fs.mkdirSync(path.dirname(f), { recursive: true }); fs.writeFileSync(f, text, opts); },
  remove: (f) => { try { fs.unlinkSync(f); return true; } catch { return false; } },
  exec: (cmd, args) => childProcess.execFileSync(cmd, args, { stdio: ['ignore', 'pipe', 'pipe'], encoding: 'utf-8', timeout: 15000 }),
  spawnDetached: (cmd, args, logFile) => {
    fs.mkdirSync(path.dirname(logFile), { recursive: true });
    const fd = fs.openSync(logFile, 'a');
    const child = childProcess.spawn(cmd, args, { detached: true, stdio: ['ignore', fd, fd], windowsHide: true });
    child.unref();
    fs.closeSync(fd);
    return child.pid;
  },
  alive: (pid) => { try { process.kill(pid, 0); return true; } catch (err) { return err.code === 'EPERM'; } },
  uptimeMs: () => os.uptime() * 1000,
  now: () => Date.now(),
  sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
};

function files() {
  const home = _deps.home();
  const pre = path.join(home, '.pre');
  const appData = _deps.env.APPDATA || path.join(home, 'AppData', 'Roaming');
  const xdgConfig = _deps.env.XDG_CONFIG_HOME || path.join(home, '.config');
  return {
    pid: path.join(pre, 'host-bridge.pid'),
    log: path.join(pre, 'logs', 'host-bridge.log'),
    item: _deps.platform === 'darwin' ? path.join(home, 'Library', 'LaunchAgents', `${LABEL}.plist`)
      : _deps.platform === 'win32' ? path.join(appData, 'Microsoft', 'Windows', 'Start Menu', 'Programs', 'Startup', 'PRE Host Bridge.vbs')
        : path.join(xdgConfig, 'autostart', 'pre-host-bridge.desktop'),
  };
}

// ── The login item, as text ────────────────────────────────────────────────

const xml = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/** One argument of a .desktop Exec line: quoted, with the two layers of escaping the format has. */
function desktopExecArg(arg) {
  return `"${String(arg).replace(/(["`$\\])/g, '\\\\$1').replace(/%/g, '%%')}"`;
}

/**
 * The login item for this system: { file, text, encoding }.
 * command = [node, script, ...args]
 */
function loginItem(command) {
  const f = files();
  if (_deps.platform === 'darwin') {
    // The helper finds cliclick, swiftc and the system tools through PATH.
    const nodeDir = path.dirname(command[0]);
    const pathValue = [...new Set([nodeDir, '/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/bin', '/usr/sbin', '/sbin'])].join(':');
    const text = `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>${LABEL}</string>
  <key>ProgramArguments</key>
  <array>
${command.map((c) => `    <string>${xml(c)}</string>`).join('\n')}
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>20</integer>
  <key>LimitLoadToSessionType</key><string>Aqua</string>
  <key>ProcessType</key><string>Interactive</string>
  <key>EnvironmentVariables</key><dict><key>PATH</key><string>${xml(pathValue)}</string></dict>
  <key>StandardOutPath</key><string>${xml(f.log)}</string>
  <key>StandardErrorPath</key><string>${xml(f.log)}</string>
</dict>
</plist>
`;
    return { file: f.item, text, encoding: 'utf-8' };
  }
  if (_deps.platform === 'win32') {
    // Window style 0: no console window. Written as UTF-16 so a profile path
    // with letters outside ASCII survives.
    const line = command.map((c) => `""${String(c).replace(/"/g, '')}""`).join(' ');
    const text = `' PRE host bridge: lets PRE see and operate this desktop.\r\n`
      + `' Remove it with: pre-host-bridge --uninstall\r\n`
      + `Set sh = CreateObject("WScript.Shell")\r\n`
      + `sh.Run "${line}", 0, False\r\n`;
    return { file: f.item, text: `\ufeff${text}`, encoding: 'utf16le' };
  }
  const text = `[Desktop Entry]
Type=Application
Name=PRE Host Bridge
Comment=Lets PRE see and operate this desktop
Exec=${command.map(desktopExecArg).join(' ')}
Terminal=false
NoDisplay=true
X-GNOME-Autostart-enabled=true
`;
  return { file: f.item, text, encoding: 'utf-8' };
}

function isInstalled() {
  return _deps.exists(files().item);
}

// ── The running helper ─────────────────────────────────────────────────────

/** The helper that holds the pid file, if it is alive: { pid, nonce } or null. */
function running() {
  const f = files();
  let info;
  try { info = JSON.parse(_deps.read(f.pid)); } catch { return null; }
  if (!info || !Number.isInteger(info.pid)) return null;
  // A file from before this boot names a process that no longer exists (and
  // its number may belong to something else by now).
  if (typeof info.started === 'number' && info.started < _deps.now() - _deps.uptimeMs() - 5000) return null;
  return _deps.alive(info.pid) ? info : null;
}

/** Called by the helper when it starts: take the pid file. */
function claim(pid, nonce) {
  _deps.write(files().pid, JSON.stringify({ pid, nonce, started: _deps.now() }));
}

/** Called by the helper now and then: is the pid file still ours? */
function stillOurs(nonce) {
  try { return JSON.parse(_deps.read(files().pid)).nonce === nonce; } catch { return false; }
}

/** Called by the helper when it leaves. */
function release(nonce) {
  if (stillOurs(nonce)) _deps.remove(files().pid);
}

function launchctl(args) {
  try { _deps.exec('launchctl', args); return true; } catch { return false; }
}

/** Ask the running helper to stop, and wait for it. Returns true when none is left. */
async function stop() {
  if (_deps.platform === 'darwin') launchctl(['bootout', `gui/${_deps.uid()}/${LABEL}`]);
  const info = running();
  if (!info) { _deps.remove(files().pid); return true; }
  _deps.remove(files().pid); // the helper sees this within a couple of seconds and leaves
  for (let i = 0; i < 40; i++) {
    if (!_deps.alive(info.pid)) return true;
    await _deps.sleep(200);
  }
  return !_deps.alive(info.pid);
}

/**
 * Start the helper at login, and now.
 * command = [node, script, ...args]. Returns { file, started }.
 */
async function install(command, { start = true } = {}) {
  const item = loginItem(command);
  await stop(); // a helper from an earlier install runs the old code
  _deps.write(item.file, item.text, { encoding: item.encoding });
  let started = false;
  if (start) {
    if (_deps.platform === 'darwin') {
      started = launchctl(['bootstrap', `gui/${_deps.uid()}`, item.file]) || launchctl(['load', '-w', item.file]);
    } else {
      _deps.spawnDetached(command[0], command.slice(1), files().log);
      started = true;
    }
  }
  return { file: item.file, started };
}

/** Stop the helper and remove the login item. Returns { removed, stopped }. */
async function uninstall() {
  const stopped = await stop();
  const removed = _deps.remove(files().item);
  return { removed, stopped };
}

module.exports = { LABEL, files, loginItem, desktopExecArg, isInstalled, running, claim, stillOurs, release, stop, install, uninstall, _deps };
