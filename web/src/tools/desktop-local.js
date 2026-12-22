// PRE — the desktop tools, run on this machine
//
// "Desktop tools" are the ones that need the user's screen session: the
// `computer` tool, screenshots, windows, the clipboard, opening an app and
// notifications. This module runs them here, and says what this machine can
// offer. Two callers:
//
//   src/desktop.js            the PRE server, when it runs on the user's own
//                             computer (the ordinary install)
//   src/host-bridge-agent.js  the small helper on the user's computer that
//                             serves a PRE server running somewhere else — in
//                             a container, say — which has no screen itself
//
// Node built-ins only (and PRE's own files): the helper must run from a bare
// checkout, without `npm install`.

const os = require('os');
const fs = require('fs');
const { execFileSync } = require('child_process');
const platform = require('../platform');

/** Every tool that acts on the user's screen session. */
const TOOLS = [
  'computer', 'screenshot', 'window_list', 'window_focus', 'display_info',
  'open_app', 'clipboard_read', 'clipboard_write', 'notify',
];

function computer() {
  return require('./computer');
}
function system() {
  return require('./system');
}

const OS = platform.IS_MAC ? 'macos' : platform.IS_WIN ? 'windows' : 'linux';

let _label = null;
/** This computer in a few words: "macOS 15.5", "Windows 11 Pro", "Ubuntu 24.04 (X11)". */
function osLabel() {
  if (_label) return _label;
  let label = '';
  try {
    if (platform.IS_MAC) {
      label = `macOS ${execFileSync('sw_vers', ['-productVersion'], { encoding: 'utf-8', timeout: 3000 }).trim()}`;
    } else if (platform.IS_WIN) {
      label = typeof os.version === 'function' ? os.version() : `Windows ${os.release()}`;
    } else {
      const rel = fs.readFileSync('/etc/os-release', 'utf-8');
      const pretty = (rel.match(/^PRETTY_NAME="?([^"\n]+)"?/m) || [])[1];
      const session = platform.desktopSession();
      label = `${pretty || 'Linux'}${session.ok ? ` (${session.wayland ? 'Wayland' : 'X11'})` : ''}`;
    }
  } catch { /* fall through to a plain name */ }
  _label = label || (platform.IS_MAC ? 'macOS' : platform.IS_WIN ? 'Windows' : 'Linux');
  return _label;
}

/** Why the `computer` tool cannot be offered here although there is a screen. */
function computerUnavailableReason() {
  const ui = require('./ui-automation');
  if (platform.IS_LINUX) {
    return 'neither way of operating apps is installed: xdotool + scrot (pointer, keyboard, pictures) or python3-gi + gir1.2-atspi-2.0 + at-spi2-core (reading the apps\' own buttons and menus)';
  }
  if (platform.IS_MAC) return ui.unavailableReason();
  return 'Windows PowerShell could not be started';
}

/**
 * What this machine can offer:
 *   { os, label, container, session: { ok, reason }, tools: [names],
 *     computer: { available, elementControl, tool, prompt } | { available: false, reason } }
 * `tool` and `prompt` are the model-facing definition and guidance, in the
 * words that fit this operating system (see computer-spec.js).
 */
function describe() {
  const session = platform.desktopSession();
  const out = {
    os: OS,
    label: osLabel(),
    container: platform.inContainer(),
    session: { ok: session.ok, reason: session.reason || '' },
    tools: [],
    computer: { available: false, reason: session.reason || '' },
  };
  if (!session.ok) return out;

  let available = false;
  let elementControl = false;
  try {
    available = computer().isAvailable();
    elementControl = available && computer().elementControlAvailable();
  } catch (err) {
    out.computer = { available: false, reason: String(err.message || err).split('\n')[0] };
  }
  if (available) {
    const spec = require('./computer-spec');
    out.computer = {
      available: true,
      elementControl,
      tool: spec.definitionFor({ elementControl }),
      prompt: spec.promptFor({ os: OS, elementControl }),
    };
  } else if (!out.computer.reason) {
    out.computer = { available: false, reason: computerUnavailableReason() };
  }
  out.tools = TOOLS.filter((t) => t !== 'computer' || available);
  return out;
}

/**
 * macOS permissions of the program running this process, as far as they can
 * be told: { accessibility, screenRecording } — true, false, or null when
 * unknown (other systems; no accessibility helper).
 */
async function permissions() {
  const none = { accessibility: null, screenRecording: null };
  if (!platform.IS_MAC) return none;
  try {
    const ui = require('./ui-automation');
    if (!ui.isAvailable()) return none;
    const res = await ui.call({ cmd: 'probe' }, { timeout: 8000 });
    if (!res || res.ok === false) return none;
    return {
      accessibility: typeof res.trusted === 'boolean' ? res.trusted : null,
      screenRecording: typeof res.screenCapture === 'boolean' ? res.screenCapture : null,
    };
  } catch {
    return none;
  }
}

/**
 * Run one desktop tool here. Returns the tool's own result: a string, which
 * for `computer` (and `screenshot`, when the computer tool takes it) is the
 * JSON envelope the tool loop unwraps.
 *   ctx.confirm(detail) → Promise<boolean>   ask before a risky step
 *   ctx.signal                               Stop
 *   ctx.preview === false                    no Live View picture
 */
async function run(name, args, ctx = {}) {
  const a = args && typeof args === 'object' ? args : {};
  if (!TOOLS.includes(name)) return `Error: "${name}" is not a desktop tool`;
  const session = platform.desktopSession();
  if (!session.ok) return `Error: ${name} needs the user's screen: ${session.reason}`;

  switch (name) {
    case 'computer':
      return computer().computerUse(a, ctx);

    case 'screenshot':
      // With the computer tool present the picture goes through its pipeline,
      // so the model sees it (and the Live View shows it) instead of a file path.
      if (computer().isAvailable()) return computer().computerUse({ action: 'screenshot' }, ctx);
      return pictureResult(system().screenshot(a));

    case 'open_app': {
      // Remember the app, so the computer tool looks at it next.
      if (a.target) computer().setTargetApp(a.target);
      const result = system().openApp(a);
      // A full-size window gives the model a clear view.
      if (a.target && computer().isAvailable() && !/^Error:/.test(result)) {
        try {
          await sleep(1000);
          computer().maximizeTargetWindow();
          // Some apps need a moment before they can be resized.
          await sleep(500);
          computer().maximizeTargetWindow();
        } catch { /* not every window can be resized */ }
      }
      return result;
    }

    case 'window_list': return system().windowList();
    case 'window_focus':
      if (a.app) computer().setTargetApp(a.app);
      return system().windowFocus(a);
    case 'display_info': return system().displayInfo();
    case 'clipboard_read': return system().clipboardRead();
    case 'clipboard_write': return system().clipboardWrite(a);
    case 'notify': return system().notify(a);
    default: return `Error: "${name}" is not a desktop tool`;
  }
}

/**
 * "Screenshot saved: <file>" → the picture itself. A file name is of no use to
 * a PRE server on another machine (a container), and the chat cannot show it.
 * A picture too large to carry stays a file name.
 */
function pictureResult(text) {
  const m = /^Screenshot saved: (.+)$/.exec(String(text).trim());
  if (!m) return text;
  try {
    const size = fs.statSync(m[1]).size;
    if (size === 0 || size > 8 * 1024 * 1024) return text;
    return JSON.stringify({
      action: 'screenshot',
      message: `Screenshot taken (also saved on the user's computer: ${m[1]})`,
      screenshot: fs.readFileSync(m[1]).toString('base64'),
    });
  } catch {
    return text;
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** A new message from the user re-arms desktop control after a failsafe stop. */
function reset() {
  try { computer().resetSafety(); } catch { /* not loaded, nothing to re-arm */ }
}

/** The reply is finished: give the keyboard back to the app the user was in. */
function turnDone() {
  try { computer().restoreFocus(); } catch { /* nothing to restore */ }
}

/** The last `computer` call in a replayable form (labels, not element numbers). */
function recordable(args) {
  try { return computer().recordableArgs(args); } catch { return { ...(args || {}) }; }
}

/** Compile the macOS accessibility helper ahead of first use. */
function warmup() {
  try { return computer().warmup(); } catch { return Promise.resolve(false); }
}

module.exports = { TOOLS, OS, osLabel, describe, permissions, run, reset, turnDone, recordable, warmup, _pictureResult: pictureResult };
