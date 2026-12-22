// PRE — host bridge: the helper's command line (entry: pre-host-bridge.js)
//
//   pre-host-bridge                 connect to the PRE server and serve its desktop requests
//   pre-host-bridge --check         what this computer can offer, and what to do about the rest
//   pre-host-bridge --setup …       save where the server is and where the shared token lives
//   pre-host-bridge --install …     start the helper at login, and now
//   pre-host-bridge --status        is it set up, running, connected
//   pre-host-bridge --stop | --uninstall
//
// Exit codes: 0 fine · 1 not ready / not connected / failed · 2 bad arguments.
// The token is never an argument and never printed: it lives in a file only
// its owner can read, or in PRE_HOST_BRIDGE_TOKEN.

const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const https = require('https');
const proto = require('./host-bridge-proto');
const service = require('./host-bridge-service');
const { HostBridgeAgent } = require('./host-bridge-agent');

const DEFAULT_URL = 'http://127.0.0.1:7749';
const ENTRY = path.join(__dirname, '..', 'pre-host-bridge.js');

function usage() {
  return [
    'pre-host-bridge — lets a PRE that runs in a container see and operate this computer\'s desktop',
    '',
    'A PRE server in a container (a holon deck, for one) has no screen. This helper runs here,',
    'in your own session, connects to that server and runs its desktop tools for it: the',
    'computer tool, screenshots, windows, the clipboard, opening apps, notifications.',
    '',
    'Usage:',
    '  pre-host-bridge                    connect and serve (stays in the foreground)',
    '  pre-host-bridge --check            what this computer can offer, and what is missing',
    '  pre-host-bridge --setup [--url URL] [--token-file FILE]',
    '                                     save the server\'s address; make the token if there is none',
    '  pre-host-bridge --install [--url URL] [--token-file FILE]',
    '                                     the same, then start the helper at login and now',
    '  pre-host-bridge --status           set up? running? connected? (exit 0 when connected)',
    '  pre-host-bridge --stop             stop the running helper',
    '  pre-host-bridge --uninstall        stop it and remove the login item',
    '',
    'Options:',
    `  --url URL          the PRE server (default ${DEFAULT_URL}); plain http only to this computer`,
    '  --token-file FILE  where the shared token lives — the server must read the same token',
    '                     (PRE_HOST_BRIDGE_TOKEN, or ~/.pre/host-bridge-token where it runs)',
    '  --config FILE      this helper\'s settings (default ~/.pre/host-bridge.json)',
    '  --replace          take over from a helper that is already running',
    '  --quiet            print problems only',
    '  --json             --check and --status as JSON',
    '',
    'What the server may do here is limited by this computer\'s own rules, which it cannot',
    'change: ~/.pre/computer.json (confirm, blockedApps, failsafe) and "tools" in the settings',
    'file. Risky steps (delete, send, pay, passwords) are asked about in the conversation.',
  ].join('\n');
}

function parseArgs(argv) {
  const out = { mode: 'run', flags: {}, url: '', config: '', tokenFile: '' };
  const modes = { '--check': 'check', '--setup': 'setup', '--install': 'install', '--uninstall': 'uninstall', '--status': 'status', '--stop': 'stop', '--help': 'help', '-h': 'help' };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (modes[a]) { out.mode = modes[a]; continue; }
    if (a === '--quiet' || a === '--replace' || a === '--json' || a === '--no-start') { out.flags[a.slice(2)] = true; continue; }
    if (a === '--url' || a === '--config' || a === '--token-file') {
      const v = argv[++i];
      if (v === undefined || v.startsWith('--')) return { error: `${a} needs a value` };
      if (a === '--url') out.url = v; else if (a === '--config') out.config = v; else out.tokenFile = v;
      continue;
    }
    return { error: `unknown argument: ${a}` };
  }
  return out;
}

// ── Settings ───────────────────────────────────────────────────────────────

function configFile(args) {
  return args.config ? path.resolve(args.config) : proto.helperConfigFile();
}

function readConfig(file) {
  try {
    const v = JSON.parse(fs.readFileSync(file, 'utf-8'));
    return v && typeof v === 'object' ? v : {};
  } catch {
    return {};
  }
}

/** Where the server is and the token to prove ourselves with: { url, token, tools, file }. */
function loadSettings(args, env = process.env) {
  const file = configFile(args);
  const cfg = readConfig(file);
  const url = args.url || env.PRE_HOST_BRIDGE_URL || cfg.url || DEFAULT_URL;
  let token = (env.PRE_HOST_BRIDGE_TOKEN || '').trim();
  if (!token && typeof cfg.token === 'string') token = cfg.token.trim();
  if (!token && cfg.tokenFile) token = proto.readTokenFile(cfg.tokenFile);
  // A server on this same machine and account keeps its copy here.
  if (!token) token = proto.readTokenFile(proto.serverTokenFile());
  return { url, token: proto.validToken(token) ? token : '', tools: Array.isArray(cfg.tools) ? cfg.tools : null, file, tokenFile: cfg.tokenFile || '' };
}

/** Save the address; make a token when there is none. Returns what was done, never the token. */
function setup(args) {
  const file = configFile(args);
  const cfg = readConfig(file);
  const url = args.url || cfg.url || DEFAULT_URL;
  const problem = HostBridgeAgent.addressProblem(url);
  if (problem) return { error: problem };
  const next = { ...cfg, url };
  let made = false;
  let where;
  if (args.tokenFile) {
    const tf = path.resolve(args.tokenFile);
    if (!proto.validToken(proto.readTokenFile(tf))) { proto.writePrivate(tf, `${proto.newToken()}\n`); made = true; }
    next.tokenFile = tf;
    delete next.token;
    where = tf;
  } else if (cfg.tokenFile && proto.validToken(proto.readTokenFile(cfg.tokenFile))) {
    where = cfg.tokenFile;
  } else if (!proto.validToken(cfg.token)) {
    next.token = proto.newToken();
    delete next.tokenFile;
    made = true;
    where = file;
  } else {
    where = file;
  }
  proto.writePrivate(file, `${JSON.stringify(next, null, 2)}\n`);
  return { file, url, tokenMade: made, tokenIn: where };
}

// ── What this computer can offer (—check) ──────────────────────────────────

const LINUX_PROGRAMS = [
  // program, what it is for, apt, dnf, pacman
  ['xdotool', 'pointer and keyboard', 'xdotool', 'xdotool', 'xdotool'],
  ['scrot', 'pictures of the screen', 'scrot', 'scrot', 'scrot'],
  ['wmctrl', 'listing windows', 'wmctrl', 'wmctrl', 'wmctrl'],
  ['xclip', 'the clipboard', 'xclip', 'xclip', 'xclip'],
  ['notify-send', 'notifications', 'libnotify-bin', 'libnotify', 'libnotify'],
];
const LINUX_ATSPI = ['python3-gi gir1.2-atspi-2.0 at-spi2-core', 'python3-gobject at-spi2-core', 'python-gobject at-spi2-core'];

/**
 * Facts in, a report out — so it can be checked for each system on any one.
 * facts: { os, label, node, nodePath, described, permissions, programs: {name: bool},
 *          atspi: bool, packageManager: 'apt'|'dnf'|'pacman'|'' }
 * Returns { ready, lines, todo }.
 */
function checkReport(facts) {
  const d = facts.described;
  const lines = [];
  const todo = [];
  const row = (k, v) => lines.push(`  ${`${k}:`.padEnd(20)}${v}`);
  row('This computer', facts.label);
  row('Node.js', `${facts.node}${facts.nodePath ? ` (${facts.nodePath})` : ''}`);
  row('Screen', d.session.ok ? 'yes' : `none: ${d.session.reason}`);

  if (!d.session.ok) {
    if (facts.os === 'linux') {
      todo.push('Run the helper inside your desktop session (a terminal on the desktop, or at login with --install): it needs the session\'s DISPLAY or WAYLAND_DISPLAY. A machine with no screen at all has no desktop to share.');
    }
    return { ready: false, lines, todo };
  }

  row('Operating apps', d.computer.available
    ? (d.computer.elementControl ? 'yes — by their own buttons, fields and menus' : 'yes — by pictures and coordinates only')
    : `no: ${d.computer.reason}`);

  let ready = d.computer.available;

  if (facts.os === 'macos') {
    const p = facts.permissions || {};
    const say = (v) => (v === true ? 'allowed' : v === false ? 'NOT allowed' : 'unknown (the accessibility helper is not built yet)');
    row('Accessibility', say(p.accessibility));
    row('Screen Recording', say(p.screenRecording));
    const who = `macOS gives these two permissions to the program that starts the helper. Started at login (--install) that is Node itself: ${facts.nodePath || 'node'}. Started from a terminal it is the terminal app.`;
    if (!d.computer.available || !d.computer.elementControl) {
      todo.push('Install the Xcode Command Line Tools so PRE can build its accessibility helper:  xcode-select --install');
    }
    if (p.accessibility === false) {
      ready = false;
      todo.push('Accessibility — without it PRE can look but not click or type. System Settings → Privacy & Security → Accessibility → add (+) the program below and switch it on.');
    }
    if (p.screenRecording === false) {
      ready = false;
      todo.push('Screen Recording — without it pictures show only the desktop background. System Settings → Privacy & Security → Screen Recording → add (+) the program below and switch it on.');
    }
    if (p.accessibility === false || p.screenRecording === false || p.accessibility === null) todo.push(who);
    lines.push(facts.permissionsFrom === 'helper'
      ? '  (As the helper that is running reports them.)'
      : '  (Checked as started from here. For the helper that starts at login, see: pre-host-bridge --status)');
  } else if (facts.os === 'linux') {
    const programs = facts.programs || {};
    const missing = LINUX_PROGRAMS.filter(([name]) => !programs[name]);
    for (const [name, what] of LINUX_PROGRAMS) row(name, programs[name] ? `yes (${what})` : `missing (${what})`);
    row('AT-SPI bindings', facts.atspi ? 'yes (reading apps\' buttons and menus)' : 'missing (reading apps\' buttons and menus)');
    const col = facts.packageManager === 'dnf' ? 3 : facts.packageManager === 'pacman' ? 4 : 2;
    const pkgs = missing.map((m) => m[col]);
    if (!facts.atspi) pkgs.push(LINUX_ATSPI[col - 2]);
    if (pkgs.length) {
      const cmd = facts.packageManager === 'dnf' ? 'sudo dnf install' : facts.packageManager === 'pacman' ? 'sudo pacman -S' : 'sudo apt install';
      todo.push(`Install what is missing:  ${cmd} ${pkgs.join(' ')}${facts.packageManager === 'apt' || !facts.packageManager ? '' : '   (package names can differ on your distribution)'}`);
    }
    if (/Wayland/.test(facts.label)) {
      todo.push('This is a Wayland session: xdotool and scrot cannot move the pointer or see the screen there. Reading and pressing apps\' own buttons (AT-SPI) still works; for the rest, choose "Xorg" / "X11" at the login screen.');
    }
  } else if (facts.os === 'windows') {
    lines.push('  Nothing to install: Windows PowerShell and UI Automation are part of Windows.');
    lines.push('  An app that runs as administrator can only be operated by a helper that does too.');
  }
  return { ready, lines, todo };
}

async function gatherFacts(local) {
  const platform = require('./platform');
  const described = local.describe();
  let permissions = null;
  try { permissions = await local.permissions(); } catch { /* unknown */ }
  const programs = {};
  let atspi = false;
  let packageManager = '';
  if (described.os === 'linux') {
    for (const [name] of LINUX_PROGRAMS) programs[name] = !!platform.whichCmd(name);
    if (!programs.xclip) programs.xclip = !!(platform.whichCmd('xsel') || platform.whichCmd('wl-paste'));
    try { atspi = require('./tools/ui-automation').isAvailable(); } catch { atspi = false; }
    packageManager = platform.whichCmd('apt-get') ? 'apt' : platform.whichCmd('dnf') ? 'dnf' : platform.whichCmd('pacman') ? 'pacman' : '';
  }
  let nodePath = process.execPath;
  try { nodePath = fs.realpathSync(process.execPath); } catch { /* keep as given */ }
  return { os: described.os, label: described.label, node: process.version, nodePath, described, permissions, programs, atspi, packageManager };
}

// ── Asking the server ──────────────────────────────────────────────────────

/** GET <url>/api/status → { ok, desktop } | { ok: false, error }. */
function serverStatus(url, timeoutMs = 4000) {
  return new Promise((resolve) => {
    let u;
    try { u = new URL(url); } catch { return resolve({ ok: false, error: 'not an address' }); }
    const lib = u.protocol === 'https:' ? https : http;
    const req = lib.get({ hostname: u.hostname.replace(/^\[|\]$/g, ''), port: u.port || (u.protocol === 'https:' ? 443 : 80), path: `${u.pathname.replace(/\/+$/, '')}/api/status` }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => {
        if (res.statusCode === 401) return resolve({ ok: false, error: 'the server wants its own token for /api/status' });
        if (res.statusCode !== 200) return resolve({ ok: false, error: `the server answered ${res.statusCode}` });
        try { resolve({ ok: true, desktop: JSON.parse(Buffer.concat(chunks).toString('utf-8')).desktop || null }); } catch { resolve({ ok: false, error: 'the answer was not JSON' }); }
      });
    });
    req.setTimeout(timeoutMs, () => req.destroy(new Error('no answer')));
    req.on('error', (err) => resolve({ ok: false, error: /ECONNREFUSED/.test(err.message) ? 'nothing answers there' : err.message }));
  });
}

// ── Modes ──────────────────────────────────────────────────────────────────

function rotateLog(file, max = 5 * 1024 * 1024) {
  try { if (fs.statSync(file).size > max) fs.renameSync(file, `${file}.1`); } catch { /* no log yet */ }
}

async function runHelper(args, io) {
  const settings = loadSettings(args);
  const problem = HostBridgeAgent.addressProblem(settings.url);
  if (problem) { io.err(`pre-host-bridge: ${problem}`); return 2; }
  if (!settings.token) {
    io.err('pre-host-bridge: not set up yet — there is no token. Run:  pre-host-bridge --setup --url <the PRE server>');
    return 1;
  }
  const local = io.local || require('./tools/desktop-local');
  const described = local.describe();
  if (!described.session.ok) {
    io.err(`pre-host-bridge: this session has no screen to share: ${described.session.reason}`);
    return 1;
  }
  const other = service.running();
  if (other && other.pid !== process.pid && !args.flags.replace) {
    io.out(`pre-host-bridge: a helper is already running (pid ${other.pid}). Use --replace to take over, --stop to end it.`);
    return 0;
  }
  const nonce = proto.nonce();
  service.claim(process.pid, nonce);
  rotateLog(service.files().log);

  // Local time: this log is read by the person at this computer.
  const two = (n) => String(n).padStart(2, '0');
  const stamp = () => { const d = new Date(); return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`; };
  const log = (line) => { if (!args.flags.quiet || /not connected|refus|disconnected|connected to/.test(line)) io.out(`${stamp()}  ${line}`); };
  log(`PRE host bridge on ${described.label}: ${described.computer.available ? `computer tool ready (${described.computer.elementControl ? 'elements' : 'pixels'})` : `no computer tool (${described.computer.reason})`}`);
  try { local.warmup().catch(() => {}); } catch { /* nothing to build */ }

  const agent = new HostBridgeAgent({ url: settings.url, token: settings.token, local, allow: settings.tools, log });
  let code = 0;
  const leave = () => { agent.stop(); };
  process.on('SIGINT', leave);
  process.on('SIGTERM', leave);
  // Removing the pid file (or another helper taking it) is the request to stop.
  const watch = setInterval(() => {
    if (!service.stillOurs(nonce)) { log('asked to stop'); agent.stop(); }
  }, 2000);
  try {
    await agent.run();
  } catch (err) {
    io.err(`pre-host-bridge: ${err.message}`);
    code = 1;
  }
  clearInterval(watch);
  process.removeListener('SIGINT', leave);
  process.removeListener('SIGTERM', leave);
  service.release(nonce);
  return code;
}

/**
 * macOS decides the two permissions per program, and the helper that starts at
 * login is not this terminal. When that helper is attached, the server knows
 * what it found: { accessibility, screenRecording } or null.
 */
async function helperPermissions(args) {
  if (!service.running()) return null;
  const settings = loadSettings(args);
  if (!settings.token) return null;
  const srv = await serverStatus(settings.url, 2500);
  const d = srv.ok ? srv.desktop : null;
  if (!d || !d.bridge || !d.bridge.connected || !d.permissions) return null;
  const p = d.permissions;
  return typeof p.accessibility === 'boolean' || typeof p.screenRecording === 'boolean' ? p : null;
}

async function check(args, io) {
  const local = io.local || require('./tools/desktop-local');
  const facts = await gatherFacts(local);
  facts.permissionsFrom = 'here';
  if (facts.os === 'macos') {
    const p = await helperPermissions(args);
    if (p) { facts.permissions = p; facts.permissionsFrom = 'helper'; }
  }
  const report = checkReport(facts);
  if (args.flags.json) {
    io.out(JSON.stringify({ ready: report.ready, os: facts.os, label: facts.label, screen: facts.described.session.ok, computer: facts.described.computer.available ? (facts.described.computer.elementControl ? 'elements' : 'pixels') : 'none', permissions: facts.permissions, permissionsFrom: facts.permissionsFrom, todo: report.todo }));
    return report.ready ? 0 : 1;
  }
  io.out('PRE host bridge — what this computer can offer');
  for (const l of report.lines) io.out(l);
  if (report.todo.length) {
    io.out('');
    io.out('To do:');
    for (const t of report.todo) io.out(`  - ${t}`);
  }
  io.out('');
  io.out(report.ready ? 'Ready: a PRE server with this bridge\'s token can see and operate this desktop.' : 'Not ready yet — see "To do" above.');
  return report.ready ? 0 : 1;
}

async function status(args, io) {
  const settings = loadSettings(args);
  const run = service.running();
  const srv = settings.token ? await serverStatus(settings.url) : { ok: false, error: 'not asked' };
  const d = srv.ok ? srv.desktop : null;
  const connected = !!(d && d.bridge && d.bridge.connected);
  if (args.flags.json) {
    io.out(JSON.stringify({ setUp: !!settings.token, url: settings.url, loginItem: service.isInstalled(), running: !!run, serverReachable: srv.ok, serverBridge: d ? d.bridge : null, connected, desktop: d }));
    return connected ? 0 : 1;
  }
  const row = (k, v) => io.out(`  ${`${k}:`.padEnd(18)}${v}`);
  io.out('PRE host bridge');
  row('Set up', settings.token ? `yes — server ${settings.url}` : `no — run: pre-host-bridge --setup --url <the PRE server>`);
  row('Starts at login', service.isInstalled() ? 'yes' : 'no  (pre-host-bridge --install)');
  row('Helper', run ? `running (pid ${run.pid})` : 'not running');
  if (settings.token) {
    if (!srv.ok) row('Server', `no answer from ${settings.url} (${srv.error})`);
    else if (!d) row('Server', 'answers, but is a PRE without the host bridge (update it)');
    else if (!d.bridge.configured) row('Server', 'answers, but has no host bridge token: it must read the same token (PRE_HOST_BRIDGE_TOKEN, or ~/.pre/host-bridge-token where it runs)');
    else if (!connected) row('Server', 'answers and expects a helper, but none is attached');
    else {
      row('Server', `connected — it sees this computer as ${d.label}; computer tool: ${d.computer}`);
      const p = d.permissions;
      if (p && (p.accessibility !== null || p.screenRecording !== null)) {
        const say = (v) => (v === true ? 'allowed' : v === false ? 'NOT allowed' : 'unknown');
        row('Permissions', `Accessibility ${say(p.accessibility)}, Screen Recording ${say(p.screenRecording)} (as the running helper reports them)`);
        if (p.accessibility === false || p.screenRecording === false) {
          io.out('                    Grant them in System Settings → Privacy & Security to the program that starts the helper');
          io.out('                    (at login: Node itself). See: pre-host-bridge --check');
        }
      }
    }
  }
  return connected ? 0 : 1;
}

async function install(args, io) {
  // --url / --token-file given here save a separate --setup call.
  let settings = loadSettings(args);
  if (args.url || args.tokenFile || !settings.token) {
    const s = setup(args);
    if (s.error) { io.err(`pre-host-bridge: ${s.error}`); return 2; }
    io.out(`Settings saved: ${s.file}${s.tokenMade ? ` (a new token was made in ${s.tokenIn})` : ''}`);
    settings = loadSettings(args);
  }
  const command = [process.execPath, ENTRY, '--quiet'];
  if (args.config) command.push('--config', path.resolve(args.config));
  // Started from a shell with no screen (over ssh, say) the helper would only
  // leave again: the login item is what starts it, inside the desktop session.
  let start = !args.flags['no-start'];
  let noScreen = '';
  if (start) {
    const session = (io.local || require('./tools/desktop-local')).describe().session;
    if (!session.ok) { start = false; noScreen = session.reason; }
  }
  const r = await service.install(command, { start });
  io.out(`Starts at login: ${r.file}`);
  if (noScreen) io.out(`Not started now — ${noScreen}. It starts when you next log in to the desktop.`);
  else if (start) io.out(r.started ? 'Started.' : 'Could not start it now; it will start at the next login. (Or run: pre-host-bridge)');
  io.out(`Log: ${service.files().log}`);
  return 0;
}

async function main(argv = process.argv.slice(2), io = {}) {
  io.out = io.out || ((s) => process.stdout.write(`${s}\n`));
  io.err = io.err || ((s) => process.stderr.write(`${s}\n`));
  const args = parseArgs(argv);
  if (args.error) { io.err(`pre-host-bridge: ${args.error}\n\n${usage()}`); return 2; }
  switch (args.mode) {
    case 'help': io.out(usage()); return 0;
    case 'check': return check(args, io);
    case 'status': return status(args, io);
    case 'setup': {
      const s = setup(args);
      if (s.error) { io.err(`pre-host-bridge: ${s.error}`); return 2; }
      io.out(`Settings saved: ${s.file}`);
      io.out(`Server: ${s.url}`);
      io.out(s.tokenMade ? `A new token was made in ${s.tokenIn}` : `Token: kept (${s.tokenIn})`);
      io.out('The PRE server must read the same token: PRE_HOST_BRIDGE_TOKEN, or the file');
      io.out('~/.pre/host-bridge-token where it runs (for a container: in the folder mounted as its ~/.pre).');
      return 0;
    }
    case 'install': return install(args, io);
    case 'stop': {
      const ok = await service.stop();
      io.out(ok ? 'The helper is stopped.' : 'The helper did not stop in time.');
      return ok ? 0 : 1;
    }
    case 'uninstall': {
      const r = await service.uninstall();
      io.out(r.removed ? 'Login item removed; the helper is stopped.' : 'There was no login item; the helper is stopped.');
      io.out(`Settings and token were kept (${configFile(args)}).`);
      return r.stopped ? 0 : 1;
    }
    default: return runHelper(args, io);
  }
}

module.exports = { main, parseArgs, usage, loadSettings, setup, checkReport, gatherFacts, serverStatus, DEFAULT_URL, LINUX_PROGRAMS };
