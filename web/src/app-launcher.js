// PRE - what an app icon does: open PRE's window, or switch to it.
//
// The icons the installers put in the Dock / Start menu / app launcher all end
// here (through pre-open.js):
//
//   gui       Start the PRE server if nothing answers on its port, then show the
//             GUI: the window that is already open if there is one, otherwise a
//             new one.
//               macOS    the native window app (PRE Desktop.app) when installed,
//                        else the default browser
//               Windows  an app window of Chrome / Edge / Brave / Chromium
//               Linux    (its own window, its own taskbar entry, its own
//                        profile in ~/.pre/app-window), else the default browser
//   terminal  Open a terminal window with the terminal chat.
//
// Everything that touches the machine goes through `_deps`, so the decisions
// can be tested for all three systems on any one of them.

'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const { pathToFileURL } = require('url');
const { spawn, execFileSync } = require('child_process');

const WEB_DIR = path.resolve(__dirname, '..');
const ROOT_DIR = path.resolve(WEB_DIR, '..');

// The window class of the app window on Linux. The desktop entry names the same
// class (StartupWMClass), which is how the dock knows the window is PRE's.
const WM_CLASS = 'pre-reasoning-engine';

const _deps = {
  platform: () => process.platform,
  env: () => process.env,
  home: () => os.homedir(),
  exists: (p) => fs.existsSync(p),
  readText: (p) => fs.readFileSync(p, 'utf-8'),
  writePrivate: (p, text) => {
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, text, { mode: 0o600 });
    try { fs.chmodSync(p, 0o600); } catch { /* Windows: the profile folder is the user's own */ }
  },
  mkdir: (p) => fs.mkdirSync(p, { recursive: true }),
  // Is `name` a program on PATH? Returns its full path or null.
  which: (name) => {
    const env = process.env;
    const exts = process.platform === 'win32' ? (env.PATHEXT || '.EXE;.CMD;.BAT').split(';') : [''];
    for (const dir of (env.PATH || '').split(path.delimiter)) {
      if (!dir) continue;
      for (const ext of exts) {
        const full = path.join(dir, name + ext);
        try { if (fs.statSync(full).isFile()) return full; } catch { /* next */ }
      }
    }
    return null;
  },
  // Run a program and wait: { ok, out }. Never throws.
  run: (file, args, opts = {}) => {
    try {
      const out = execFileSync(file, args, { encoding: 'utf-8', timeout: opts.timeout || 15000, stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true, env: opts.env || process.env });
      return { ok: true, out: String(out || '').trim() };
    } catch (err) {
      return { ok: false, out: String((err && err.stdout) || '').trim() };
    }
  },
  // Start a program and let it go (it outlives this process). `onExit(code, err)`
  // is told if it ends, or could not be started, while this process is still here.
  launch: (file, args, opts = {}) => {
    const child = spawn(file, args, { detached: true, stdio: opts.stdio || 'ignore', cwd: opts.cwd, env: opts.env || process.env, windowsHide: opts.windowsHide !== false });
    child.on('error', (err) => { if (opts.onExit) opts.onExit(-1, err); });
    if (opts.onExit) child.on('exit', (code) => opts.onExit(code === null ? -1 : code));
    child.unref();
    return child.pid;
  },
  // Does the PRE server answer on its port?
  answers: (url, timeoutMs = 2500) => new Promise((resolve) => {
    const req = http.get(url + '/api/status', { timeout: timeoutMs }, (res) => {
      res.resume();
      resolve(res.statusCode > 0 && res.statusCode < 500);
    });
    req.on('timeout', () => { req.destroy(); resolve(false); });
    req.on('error', () => resolve(false));
  }),
  sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
  node: () => process.execPath,
  openLog: (p) => { fs.mkdirSync(path.dirname(p), { recursive: true }); return fs.openSync(p, 'a'); },
  fileSize: (p) => { try { return fs.statSync(p).size; } catch { return 0; } },
  // The text of a file from a byte offset on ('' when it cannot be read).
  readFrom: (p, offset) => {
    try {
      const buf = fs.readFileSync(p);
      return buf.subarray(Math.min(offset, buf.length)).toString('utf-8');
    } catch { return ''; }
  },
};

// ── Where PRE is ─────────────────────────────────────────────────────────────

function port() {
  const p = parseInt(_deps.env().PRE_WEB_PORT || '', 10);
  return Number.isInteger(p) && p > 0 && p < 65536 ? p : 7749;
}

function baseUrl() {
  return `http://localhost:${port()}`;
}

/** The install token, when this install asks for one (PRE_REQUIRE_AUTH=1). */
function authToken() {
  try {
    const t = _deps.readText(path.join(_deps.home(), '.pre', 'auth-token')).replace(/[\r\n\s]/g, '');
    return /^[A-Za-z0-9._~-]+$/.test(t) ? t : '';
  } catch { return ''; }
}

/** The address a browser is sent to. The token rides in the fragment, which is never sent to the server. */
function launchUrl() {
  const token = authToken();
  return token ? `${baseUrl()}/#token=${token}` : `${baseUrl()}/`;
}

/**
 * The environment for a Windows PowerShell this process starts. Started from a
 * PowerShell 7 window, this process carries PowerShell 7's module folders
 * (PSModulePath); Windows PowerShell would load PowerShell 7's copies of its
 * own modules from them and fail. Without the variable it uses its own.
 */
function powershellEnv() {
  const env = { ..._deps.env() };
  for (const key of Object.keys(env)) if (/^psmodulepath$/i.test(key)) delete env[key];
  return env;
}

// ── The server ───────────────────────────────────────────────────────────────

/** How to start the PRE server on this system, as a program and its arguments. */
function serverCommand() {
  if (_deps.platform() === 'win32') {
    return {
      file: 'powershell.exe',
      args: ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden', '-File', path.join(WEB_DIR, 'pre-server.ps1'), '-quiet'],
    };
  }
  return { file: 'bash', args: [path.join(WEB_DIR, 'pre-server.sh')] };
}

/**
 * Why the server start script gave up, in its own words: what it wrote to the
 * log since `logStart`, from its ERROR line on (else its last lines).
 */
function serverStartReason(logFile, logStart) {
  const clean = (text) => String(text || '')
    .replace(/\u001b\[[0-9;]*[A-Za-z]/g, '')
    .split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  let lines = clean(_deps.readFrom(logFile, logStart));
  const at = lines.findIndex((l) => /^(ERROR|Error|error)\b/.test(l));
  lines = at >= 0 ? lines.slice(at, at + 4) : lines.slice(-3);
  if (!lines.length && _deps.platform() === 'win32') {
    // pre-server.ps1 -quiet writes its reason here: "<date> <time>  <reason>"
    const own = clean(_deps.readFrom(path.join(_deps.home(), '.pre', 'logs', 'server-start.log'), 0)).pop() || '';
    lines = [own.replace(/^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\s+/, '')].filter(Boolean);
  }
  return lines.join(' ').replace(/^(ERROR|Error|error):?\s*/, '').replace(/\s+/g, ' ').slice(0, 500);
}

/**
 * Make sure the server answers; start it when it does not.
 * Returns { ok, started, error }.
 */
async function ensureServer({ waitMs } = {}) {
  const url = baseUrl();
  if (await _deps.answers(url)) return { ok: true, started: false };

  const cmd = serverCommand();
  const env = { ..._deps.env() };
  // A window opened from an icon gets a short PATH: add the usual homes of Node.js.
  if (_deps.platform() !== 'win32') {
    const extra = [path.dirname(_deps.node()), '/opt/homebrew/bin', '/usr/local/bin', path.join(_deps.home(), '.local', 'bin')];
    env.PATH = [...extra, env.PATH || ''].filter(Boolean).join(path.delimiter);
  }
  let stdio = 'ignore';
  const logFile = path.join(_deps.home(), '.pre', 'logs', 'launcher-server.log');
  const logStart = _deps.fileSize(logFile);
  try { const fd = _deps.openLog(logFile); stdio = ['ignore', fd, fd]; } catch { /* no log, still start */ }
  // The start script becomes the server, so it only ends early when it gave up.
  let ended = null;
  try {
    _deps.launch(cmd.file, cmd.args, { cwd: WEB_DIR, env, stdio, onExit: (code, err) => { ended = { code, err }; } });
  } catch (err) {
    return { ok: false, started: false, error: `PRE's server could not be started: ${err.message}` };
  }

  const envWait = parseInt(_deps.env().PRE_OPEN_WAIT_MS || '', 10);
  const limit = waitMs || (envWait > 0 ? envWait : 90000);
  const until = Date.now() + limit;
  while (Date.now() < until) {
    await _deps.sleep(ended ? 250 : 1000);
    if (await _deps.answers(url)) return { ok: true, started: true };
    if (ended && ended.err) {
      return { ok: false, started: false, error: `PRE's server could not be started: ${ended.err.message}` };
    }
    if (ended && ended.code !== 0) {
      const reason = serverStartReason(logFile, logStart);
      return {
        ok: false, started: false,
        error: reason
          ? `PRE's server did not start. ${reason}`
          : `PRE's server did not start (its start script ended with code ${ended.code}). See ${logFile}.`,
      };
    }
  }
  return {
    ok: false, started: true,
    error: `PRE's server did not answer on port ${port()} within ${Math.round(limit / 1000)} seconds. See ${logFile}`
      + (_deps.platform() === 'win32' ? ` and ${path.join(_deps.home(), '.pre', 'logs', 'server-start.log')}` : '') + '.',
  };
}

// ── The window ───────────────────────────────────────────────────────────────

/** A Chrome-family browser that can show PRE in a window of its own, or null. */
function findAppBrowser() {
  const env = _deps.env();
  const override = env.PRE_APP_BROWSER;
  if (override) return _deps.exists(override) ? override : (_deps.which(override) || null);
  const plat = _deps.platform();
  if (plat === 'win32') {
    const roots = [env.ProgramFiles, env['ProgramFiles(x86)'], env.LOCALAPPDATA].filter(Boolean);
    const tails = [
      ['Google', 'Chrome', 'Application', 'chrome.exe'],
      ['Microsoft', 'Edge', 'Application', 'msedge.exe'],
      ['BraveSoftware', 'Brave-Browser', 'Application', 'brave.exe'],
      ['Chromium', 'Application', 'chrome.exe'],
    ];
    for (const tail of tails) {
      for (const root of roots) {
        const full = path.win32.join(root, ...tail);
        if (_deps.exists(full)) return full;
      }
    }
    return null;
  }
  if (plat === 'linux') {
    for (const name of ['google-chrome-stable', 'google-chrome', 'chromium', 'chromium-browser', 'brave-browser', 'microsoft-edge-stable', 'microsoft-edge']) {
      const full = _deps.which(name);
      if (full) return full;
    }
    return null;
  }
  return null; // macOS has the native window app instead
}

/** The folder that holds the app window's own browser profile. */
function profileDir() {
  return path.join(_deps.home(), '.pre', 'app-window');
}

/** The macOS window app, where the installer put it, or null. */
function findMacApp() {
  const env = _deps.env();
  const candidates = [
    env.PRE_DESKTOP_APP,
    path.join(_deps.home(), 'Applications', 'PRE Desktop.app'),
    '/Applications/PRE Desktop.app',
  ].filter(Boolean);
  return candidates.find((p) => _deps.exists(path.join(p, 'Contents', 'MacOS', 'pre-desktop'))) || null;
}

/** The PowerShell that brings the app window's process to the front. Prints focused | found | none. */
function windowsFocusScript(profile, exeName) {
  const q = (s) => String(s).replace(/'/g, "''");
  return [
    "$ErrorActionPreference = 'SilentlyContinue'",
    "Add-Type @'",
    'using System;',
    'using System.Runtime.InteropServices;',
    'public static class PreAppWindow {',
    '  [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr h);',
    '  [DllImport("user32.dll")] static extern bool ShowWindowAsync(IntPtr h, int cmd);',
    '  [DllImport("user32.dll")] static extern bool IsIconic(IntPtr h);',
    '  [DllImport("user32.dll")] static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);',
    '  public static bool Show(IntPtr h) {',
    '    if (IsIconic(h)) ShowWindowAsync(h, 9);',
    '    if (SetForegroundWindow(h)) return true;',
    '    // Windows refuses a foreground change from a process that holds no input:',
    '    // a tap of Alt lifts that for the next call.',
    '    keybd_event(0x12, 0, 0, UIntPtr.Zero);',
    '    keybd_event(0x12, 0, 2, UIntPtr.Zero);',
    '    return SetForegroundWindow(h);',
    '  }',
    '}',
    "'@",
    `$needle = '${q(profile)}'`,
    `$filter = "Name='${q(exeName)}'"`,
    '$handle = [IntPtr]::Zero',
    'foreach ($p in @(Get-CimInstance Win32_Process -Filter $filter)) {',
    '  if (-not $p.CommandLine) { continue }',
    '  if (-not $p.CommandLine.Contains($needle)) { continue }',
    "  if ($p.CommandLine -match '--type=') { continue }",
    '  $gp = Get-Process -Id $p.ProcessId',
    '  if ($gp -and $gp.MainWindowHandle -ne [IntPtr]::Zero) { $handle = $gp.MainWindowHandle; break }',
    '}',
    "if ($handle -eq [IntPtr]::Zero) { 'none'; exit 0 }",
    "if ([PreAppWindow]::Show($handle)) { 'focused' } else { 'found' }",
  ].join('\r\n');
}

/**
 * Bring the app window to the front when it is open.
 * Returns 'focused', 'found' (open, but the system did not let it come forward) or 'none'.
 */
function focusAppWindow(browser) {
  const plat = _deps.platform();
  if (plat === 'win32') {
    const script = windowsFocusScript(profileDir(), path.win32.basename(browser || 'msedge.exe'));
    const encoded = Buffer.from(script, 'utf16le').toString('base64');
    const r = _deps.run('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', encoded], { timeout: 20000, env: powershellEnv() });
    const word = (r.out.split(/\r?\n/).pop() || '').trim();
    return word === 'focused' || word === 'found' ? word : 'none';
  }
  if (plat === 'linux') {
    if (!_deps.env().DISPLAY) return 'none';
    const wmctrl = _deps.which('wmctrl');
    if (wmctrl) {
      const list = _deps.run(wmctrl, ['-lx']);
      const line = list.ok ? list.out.split('\n').find((l) => l.toLowerCase().includes(WM_CLASS)) : null;
      if (!line) return 'none';
      return _deps.run(wmctrl, ['-ia', line.split(/\s+/)[0]]).ok ? 'focused' : 'found';
    }
    const xdotool = _deps.which('xdotool');
    if (xdotool) {
      const found = _deps.run(xdotool, ['search', '--class', WM_CLASS]);
      const id = found.ok ? found.out.split('\n').filter(Boolean).pop() : null;
      if (!id) return 'none';
      return _deps.run(xdotool, ['windowactivate', id]).ok ? 'focused' : 'found';
    }
  }
  return 'none';
}

/** The arguments that open PRE in a window of its own. */
function appWindowArgs() {
  const profile = profileDir();
  let target = launchUrl();
  // With an install token, the address goes through a private page instead of
  // the command line, where other accounts on the machine could read it.
  if (authToken()) {
    const page = path.join(profile, 'open.html');
    const html = `<!DOCTYPE html><meta charset="utf-8"><title>PRE</title><script>location.replace(${JSON.stringify(target)});</script>`;
    _deps.writePrivate(page, html);
    target = pathToFileURL(page, { windows: _deps.platform() === 'win32' }).href;
  }
  const args = [
    `--app=${target}`,
    `--user-data-dir=${profile}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--window-size=1320,880',
  ];
  if (_deps.platform() === 'linux') args.push(`--class=${WM_CLASS}`);
  const extra = (_deps.env().PRE_APP_BROWSER_ARGS || '').split(/\s+/).filter(Boolean);
  return [...args, ...extra];
}

/** Open an address in the default browser. */
function openInBrowser(url) {
  const plat = _deps.platform();
  if (plat === 'darwin') return _deps.launch('open', [url]);
  if (plat === 'win32') return _deps.launch('rundll32.exe', ['url.dll,FileProtocolHandler', url]);
  const opener = _deps.which('xdg-open') || _deps.which('gio');
  if (!opener) throw new Error(`no way to open a browser was found (xdg-open is missing). Open ${baseUrl()} yourself.`);
  return _deps.launch(opener, path.basename(opener) === 'gio' ? ['open', url] : [url]);
}

/**
 * How the GUI will be shown on this system: { how, ... } with how =
 * 'native-app' | 'app-window' | 'browser'.
 */
function guiPlan({ browser: forceBrowser = false } = {}) {
  const wantsBrowser = forceBrowser || /^(browser|tab)$/i.test(_deps.env().PRE_OPEN || '');
  const plat = _deps.platform();
  if (!wantsBrowser && plat === 'darwin') {
    const app = findMacApp();
    if (app) return { how: 'native-app', app };
  }
  if (!wantsBrowser && (plat === 'win32' || plat === 'linux')) {
    const exe = findAppBrowser();
    if (exe) return { how: 'app-window', browser: exe, profile: profileDir() };
  }
  return { how: 'browser' };
}

/**
 * Show the GUI. Returns { ok, how, switched, error }.
 * `switched` is true when a window that was already open was brought forward.
 */
async function openGui(opts = {}) {
  const server = await ensureServer(opts);
  if (!server.ok) return { ok: false, how: null, switched: false, error: server.error };

  const plan = guiPlan(opts);
  try {
    if (plan.how === 'native-app') {
      // `open` starts the app, or brings the running one forward
      _deps.launch('open', ['-a', plan.app]);
      return { ok: true, how: plan.how, switched: false, startedServer: server.started };
    }
    if (plan.how === 'app-window') {
      const seen = focusAppWindow(plan.browser);
      if (seen === 'focused') return { ok: true, how: plan.how, switched: true, startedServer: server.started };
      _deps.mkdir(plan.profile);
      _deps.launch(plan.browser, appWindowArgs(), { windowsHide: false });
      return { ok: true, how: plan.how, switched: false, startedServer: server.started };
    }
    openInBrowser(launchUrl());
    return { ok: true, how: 'browser', switched: false, startedServer: server.started };
  } catch (err) {
    return { ok: false, how: plan.how, switched: false, error: err.message };
  }
}

// ── The terminal chat ────────────────────────────────────────────────────────

/** The terminal emulators tried on Linux, each with how it takes a command. */
const LINUX_TERMINALS = [
  ['xdg-terminal-exec', []],
  ['x-terminal-emulator', ['-e']],
  ['gnome-terminal', ['--']],
  ['kgx', ['--']],
  ['konsole', ['-e']],
  ['xfce4-terminal', ['-x']],
  ['mate-terminal', ['-x']],
  ['tilix', ['-e']],
  ['kitty', []],
  ['alacritty', ['-e']],
  ['wezterm', ['start', '--']],
  ['foot', []],
  ['xterm', ['-e']],
];

/** How the terminal chat is opened on this system: { file, args } or { error }. */
function terminalPlan() {
  const plat = _deps.platform();
  const cli = path.join(WEB_DIR, 'pre-cli.js');
  if (plat === 'darwin') {
    const script = path.join(ROOT_DIR, 'PRE Terminal.command');
    if (!_deps.exists(script)) return { error: `${script} is missing.` };
    return { file: 'open', args: ['-a', 'Terminal', script] };
  }
  if (plat === 'win32') {
    const script = path.win32.join(ROOT_DIR, 'PRE CLI.cmd');
    // start "<title>" "<program>": a new console window that closes with the chat
    return { file: 'cmd.exe', args: ['/c', 'start', 'PRE - Terminal', script], visible: true };
  }
  const env = _deps.env();
  const named = env.TERMINAL && (_deps.which(env.TERMINAL) || (_deps.exists(env.TERMINAL) ? env.TERMINAL : null));
  const node = _deps.node();
  if (named) return { file: named, args: ['-e', node, cli] };
  for (const [name, prefix] of LINUX_TERMINALS) {
    const full = _deps.which(name);
    if (full) return { file: full, args: [...prefix, node, cli] };
  }
  return { error: 'No terminal program was found. Open a terminal and run: pre-cli' };
}

/** Open a terminal window with the terminal chat. Returns { ok, error }. */
function openTerminal() {
  const plan = terminalPlan();
  if (plan.error) return { ok: false, error: plan.error };
  try {
    _deps.launch(plan.file, plan.args, { windowsHide: !plan.visible, cwd: _deps.home() });
    return { ok: true };
  } catch (err) {
    return { ok: false, error: err.message };
  }
}

// ── Saying what went wrong, to someone who clicked an icon ───────────────────

/** Show a short message on screen (there is no terminal to print to). Best effort. */
function showProblem(message) {
  const plat = _deps.platform();
  const text = String(message || '').slice(0, 600);
  try {
    if (plat === 'darwin') {
      _deps.launch('osascript', ['-e', `display alert "PRE" message ${JSON.stringify(text)}`]);
    } else if (plat === 'win32') {
      const script = `Add-Type -AssemblyName System.Windows.Forms; [void][System.Windows.Forms.MessageBox]::Show('${text.replace(/'/g, "''")}', 'PRE')`;
      _deps.launch('powershell.exe', ['-NoProfile', '-WindowStyle', 'Hidden', '-EncodedCommand', Buffer.from(script, 'utf16le').toString('base64')], { env: powershellEnv() });
    } else {
      const notify = _deps.which('notify-send');
      const zenity = _deps.which('zenity');
      if (zenity) _deps.launch(zenity, ['--error', '--title=PRE', `--text=${text}`]);
      else if (notify) _deps.launch(notify, ['PRE', text]);
    }
  } catch { /* nothing more to do */ }
}

module.exports = {
  WM_CLASS, WEB_DIR, ROOT_DIR,
  port, baseUrl, launchUrl, authToken,
  serverCommand, ensureServer, serverStartReason,
  findAppBrowser, findMacApp, profileDir, appWindowArgs, focusAppWindow, windowsFocusScript,
  guiPlan, openGui, openInBrowser,
  terminalPlan, openTerminal, showProblem, powershellEnv,
  _deps,
};
