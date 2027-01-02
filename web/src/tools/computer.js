// PRE Web GUI — Computer Use tool (cross-platform desktop automation)
//
// Two ways to operate an application, behind one tool:
//
//   Elements  The app's own interface tree (buttons, fields, menus) read
//             through the OS accessibility API. The model works with named,
//             numbered elements: see → click "Save" → type into "Name".
//             Fast, exact, and needs no screenshot. See ui-automation.js.
//
//   Pixels    Screenshot → vision → click x,y. Works on anything that draws
//             to the screen, and is the fallback when an app exposes no
//             elements or the accessibility helper is missing.
//
// macOS: Accessibility helper + screencapture (+ cliclick when installed)
// Windows: UI Automation helper + user32.dll P/Invoke via PowerShell (computer-win32.js)
// Linux: AT-SPI helper + xdotool/scrot (computer-linux.js)
//
// When a target app is set (via open, see, open_app or window_focus),
// screenshots capture only that app's window and coordinates are
// window-relative.

const { execSync, execFileSync } = require('child_process');
const fs = require('fs');
const platform = require('../platform');
const { IS_WIN, IS_LINUX } = platform;
const ui = require('./ui-automation');

const IS_MAC = !IS_WIN && !IS_LINUX;

// Load platform-specific backend
const win32 = IS_WIN ? require('./computer-win32') : null;
const linux = IS_LINUX ? require('./computer-linux') : null;

// Check if cliclick is installed (macOS only; optional when the helper is present)
let cliclickPath = null;
if (IS_MAC) {
  try {
    cliclickPath = execSync('which cliclick', { encoding: 'utf-8', timeout: 3000, stdio: ['ignore', 'pipe', 'ignore'] }).trim();
  } catch {}
}

// Track the target app for window-specific capture and auto-focus.
let _targetApp = null;
let _targetPid = null;
let _targetWindow = null;
// Track the previously focused app so we can restore focus after computer use.
let _previousApp = null;
// Window offset: model outputs window-relative coords, we translate to screen-absolute.
let _windowOffset = { x: 0, y: 0 };
// Coordinate scale factor: when screenshots are downscaled (large monitors), multiply model coords back up.
let _coordScale = 1.0;
// Max screenshot width sent to model — larger images are downscaled for better vision accuracy.
const MAX_CAPTURE_WIDTH = 1600;

// Latest numbered look at the target app's interface.
let _snap = null;
let _snapAt = 0;
let _snapDirty = false; // input was sent since the last look
const _refs = new ui.RefTable();

// Failsafe: pointer in the top-left screen corner halts desktop control.
let _halted = false;
let _cursorCheckedAt = 0;
const FAILSAFE_MESSAGE = 'Error: Desktop control was halted by the user (the pointer was moved into the top-left corner of the screen). '
  + 'Stop using the computer tool now and tell the user what you had done so far. Control resumes with their next message, once the pointer is away from that corner.';

// What the last call did, in a form a workflow can replay.
let _lastRecordable = null;

// Click-loop detection: track recent click coordinates to warn/block when stuck.
const _recentClicks = [];
const CLICK_HISTORY_SIZE = 8;
const CLICK_PROXIMITY_THRESHOLD = 50;

function recordClick(x, y) {
  _recentClicks.push({ x: parseInt(x), y: parseInt(y), ts: Date.now() });
  if (_recentClicks.length > CLICK_HISTORY_SIZE) _recentClicks.shift();
}

function checkClickLoop(x, y) {
  if (_recentClicks.length < 3) return null;
  const cx = parseInt(x);
  const cy = parseInt(y);
  let nearby = 0;
  for (const click of _recentClicks) {
    const dist = Math.sqrt((click.x - cx) ** 2 + (click.y - cy) ** 2);
    if (dist < CLICK_PROXIMITY_THRESHOLD) nearby++;
  }
  const modKey = (IS_WIN || IS_LINUX) ? 'ctrl' : 'cmd';
  const better = ui.isAvailable()
    ? 'use action=see to list the window\'s elements and click one by number or label'
    : `use key action with "${modKey}+f" to open search, or type in a visible search field, or use keyboard shortcuts`;
  if (nearby >= 5) {
    return {
      level: 'block',
      message: `ERROR: CLICK BLOCKED — You have clicked near (${cx}, ${cy}) ${nearby} times with no progress. This click was NOT executed. You MUST try a completely different approach NOW: ${better}, or scroll, or report your findings to the user. Do NOT click this area again.`,
    };
  }
  if (nearby >= 3) {
    return {
      level: 'warn',
      message: `WARNING: You have clicked near (${cx}, ${cy}) ${nearby} times. This area is not responding to clicks. Try a DIFFERENT approach: ${better}, or report what you see.`,
    };
  }
  return null;
}

function resetClickHistory() {
  _recentClicks.length = 0;
}

function setTargetApp(appName) {
  if (!_targetApp && appName) {
    try {
      if (IS_WIN) {
        _previousApp = win32.getForegroundApp();
      } else if (IS_LINUX) {
        _previousApp = linux.getForegroundApp();
      } else {
        _previousApp = runAppleScript(
          'tell application "System Events" to get name of first application process whose frontmost is true'
        );
      }
    } catch {}
  }
  if (ui.norm(appName) !== ui.norm(_targetApp)) {
    _targetPid = null;
    _targetWindow = null;
    _snap = null;
  }
  _targetApp = appName;
  _windowOffset = { x: 0, y: 0 };
  _coordScale = 1.0;
  resetClickHistory();
}

function ensureTargetFocused() {
  if (_targetApp && process.env.PRE_COMPUTER_NO_FOCUS !== '1') {
    try {
      if (IS_WIN) {
        win32.focusWindow(_targetApp);
      } else if (IS_LINUX) {
        linux.focusWindow(_targetApp);
      } else {
        runAppleScript(`tell application "${_targetApp}" to activate`);
      }
    } catch {}
  }
}

/** Bring the app being operated to the front (needed for menus, keys and the pointer). */
async function focusTarget(snap = _snap) {
  if (process.env.PRE_COMPUTER_NO_FOCUS === '1') return;
  try {
    if (IS_WIN) {
      const name = _targetApp || (snap && snap.app && snap.app.name);
      if (name) win32.focusWindow(name);
    } else if (IS_LINUX) {
      const title = (snap && snap.window && snap.window.title) || _targetApp;
      if (title) linux.focusWindow(title);
    } else if (ui.isAvailable() && (snap || _targetApp)) {
      const req = { cmd: 'activate' };
      if (snap && snap.app && snap.app.pid) req.pid = snap.app.pid;
      else req.app = _targetApp;
      if (snap && snap.window && snap.window.title) req.window = snap.window.title;
      const res = await ui.call(req, { timeout: 6000 });
      if (res.ok) await sleep(120);
      else ensureTargetFocused();
    } else {
      ensureTargetFocused();
    }
  } catch {}
}

function runAppleScript(script, timeout = 5000) {
  return execSync('osascript', {
    input: script,
    encoding: 'utf-8',
    timeout,
  }).trim();
}

function maximizeTargetWindow() {
  if (!_targetApp) return;
  try {
    ensureTargetFocused();
    if (IS_WIN) {
      // Windows: maximize via ShowWindow SW_MAXIMIZE
      const safeName = _targetApp.replace(/'/g, "''").replace(/\.exe$/i, '');
      execSync(`powershell.exe -NoProfile -Command "Add-Type @'
using System; using System.Runtime.InteropServices;
public class WMax { [DllImport(\\\"user32.dll\\\")] public static extern bool ShowWindow(IntPtr h, int c); }
'@; $p = Get-Process -Name '${safeName}' -EA SilentlyContinue | ? { $_.MainWindowHandle -ne [IntPtr]::Zero } | Select -First 1; if($p){[WMax]::ShowWindow($p.MainWindowHandle, 3)}"`, { timeout: 10000, windowsHide: true, encoding: 'utf-8' });
      console.log(`[computer] Maximized ${_targetApp} (Windows)`);
    } else if (IS_LINUX) {
      // Linux: wmctrl or xdotool for maximize
      try {
        const wid = execSync(`xdotool search --name '${_targetApp.replace(/'/g, "'\\''")}' | head -1`, { encoding: 'utf-8', timeout: 5000 }).trim();
        if (wid && /^\d+$/.test(wid)) {
          execSync(`wmctrl -i -r ${wid} -b add,maximized_vert,maximized_horz`, { encoding: 'utf-8', timeout: 5000 });
        }
      } catch {
        // wmctrl not available, try xdotool key shortcut
        try {
          execSync('xdotool key super+Up', { encoding: 'utf-8', timeout: 5000 });
        } catch {}
      }
      console.log(`[computer] Maximized ${_targetApp} (Linux)`);
    } else {
      const processName = runAppleScript(
        'tell application "System Events" to get name of first application process whose frontmost is true'
      );
      if (!processName) return;
      const size = getScreenSize();
      const w = size.width;
      const h = size.height - 25;
      runAppleScript(`
        tell application "System Events"
          tell process "${processName}"
            set position of window 1 to {0, 25}
            set size of window 1 to {${w}, ${h}}
          end tell
        end tell
      `);
      console.log(`[computer] Maximized ${processName} to ${w}x${h}`);
    }
    _snapDirty = true;
  } catch (err) {
    console.log(`[computer] maximizeTargetWindow failed: ${err.message}`);
  }
}

function restoreFocus() {
  if (_previousApp && process.env.PRE_COMPUTER_NO_FOCUS !== '1') {
    try {
      if (IS_WIN) {
        win32.focusWindow(_previousApp);
      } else if (IS_LINUX) {
        linux.focusWindow(_previousApp);
      } else {
        runAppleScript(`tell application "${_previousApp}" to activate`);
      }
      console.log(`[computer] Restored focus to ${_previousApp}`);
    } catch {}
  }
  _previousApp = null;
  _targetApp = null;
  _targetPid = null;
  _targetWindow = null;
  // Element numbers belong to the run that listed them.
  _snap = null;
}

function getWindowBounds(appName) {
  if (IS_WIN) return win32.getWindowBounds(appName);
  if (IS_LINUX) return linux.getWindowBounds(appName);
  try {
    const out = runAppleScript(`
      tell application "System Events"
        tell process "${appName}"
          get {position, size} of window 1
        end tell
      end tell
    `);
    const parts = out.split(',').map(s => parseInt(s.trim()));
    if (parts.length >= 4) {
      return { x: parts[0], y: parts[1], width: parts[2], height: parts[3] };
    }
  } catch {}
  return null;
}

/** Element-level control (accessibility tree) is usable on this machine. */
function elementControlAvailable() {
  return ui.isAvailable();
}

function isAvailable() {
  if (IS_WIN) return win32.isAvailable();
  if (IS_LINUX) return linux.isAvailable() || ui.isAvailable();
  // macOS: the helper covers input by itself; cliclick is used when present.
  return !!cliclickPath || ui.isAvailable();
}

function getScreenSize() {
  if (IS_WIN) return win32.getScreenSize();
  if (IS_LINUX) return linux.getScreenSize();
  try {
    const out = execSync(
      "osascript -e 'tell application \"Finder\" to get bounds of window of desktop'",
      { encoding: 'utf-8', timeout: 5000 }
    ).trim();
    const parts = out.split(',').map(s => parseInt(s.trim()));
    if (parts.length >= 4) return { width: parts[2], height: parts[3] };
  } catch {}
  try {
    const out = execSync(
      "system_profiler SPDisplaysDataType 2>/dev/null | grep Resolution",
      { encoding: 'utf-8', timeout: 5000 }
    ).trim();
    const match = out.match(/(\d+)\s*x\s*(\d+)/);
    if (match) return { width: parseInt(match[1]), height: parseInt(match[2]) };
  } catch {}
  return { width: 1920, height: 1080 };
}

/** The window of the last look, as a capture region — when its position can be trusted. */
function regionFromSnap(maxAgeMs = 15000) {
  if (!_snap || Date.now() - _snapAt > maxAgeMs || _snap.frames === false) return null;
  const f = _snap.window && _snap.window.frame;
  if (!f || f.length < 4 || f[2] < 50 || f[3] < 50) return null;
  return { x: Math.round(f[0]), y: Math.round(f[1]), width: Math.round(f[2]), height: Math.round(f[3]) };
}

/**
 * Capture the target window (or the whole desktop).
 * opts.region — capture exactly this screen rectangle and do not touch focus.
 */
function takeScreenshot(opts = {}) {
  if (DRY_INPUT) return { base64: '', width: 0, height: 0 };
  let region = opts.region || null;
  if (!region && _targetApp) {
    ensureTargetFocused();
    const bounds = getWindowBounds(_targetApp);
    if (bounds && bounds.width > 50 && bounds.height > 50) region = bounds;
  }
  _windowOffset = region ? { x: region.x, y: region.y } : { x: 0, y: 0 };

  if (IS_WIN) {
    const result = win32.takeScreenshot(region, MAX_CAPTURE_WIDTH);
    _coordScale = result.scale;
    return { base64: result.base64, width: result.width, height: result.height };
  }
  if (IS_LINUX) {
    const result = linux.takeScreenshot(region, MAX_CAPTURE_WIDTH);
    if (result.fullScreen) _windowOffset = { x: 0, y: 0 };
    _coordScale = result.scale;
    return { base64: result.base64, width: result.width, height: result.height };
  }
  return takeScreenshotMac(region);
}

function takeScreenshotMac(region) {
  const outPath = `/tmp/pre_computer_${Date.now()}.png`;
  let logicalWidth, logicalHeight;

  if (region) {
    execSync(`screencapture -x -R ${region.x},${region.y},${region.width},${region.height} '${outPath}'`, { timeout: 10000 });
    logicalWidth = region.width;
    logicalHeight = region.height;
  } else {
    execSync(`screencapture -x -D 1 '${outPath}'`, { timeout: 10000 });
    const size = getScreenSize();
    logicalWidth = size.width;
    logicalHeight = size.height;
  }

  let finalWidth = logicalWidth;
  let finalHeight = logicalHeight;
  if (logicalWidth > MAX_CAPTURE_WIDTH) {
    _coordScale = logicalWidth / MAX_CAPTURE_WIDTH;
    finalWidth = MAX_CAPTURE_WIDTH;
    finalHeight = Math.round(logicalHeight / _coordScale);
  } else {
    _coordScale = 1.0;
  }
  try {
    execSync(`sips --resampleWidth ${finalWidth} '${outPath}' > /dev/null 2>&1`, { timeout: 5000 });
  } catch {}

  const buffer = fs.readFileSync(outPath);
  fs.unlinkSync(outPath);
  return { base64: buffer.toString('base64'), width: finalWidth, height: finalHeight };
}

function run(cmd, timeout = 10000) {
  return execSync(cmd, { encoding: 'utf-8', timeout, maxBuffer: 64 * 1024 }).trim();
}

function toScreen(x, y) {
  return {
    x: Math.round(parseInt(x) * _coordScale) + _windowOffset.x,
    y: Math.round(parseInt(y) * _coordScale) + _windowOffset.y,
  };
}

function sleep(ms) {
  return new Promise(r => setTimeout(r, ms));
}

// ── Raw input (screen coordinates, whichever backend this platform has) ────

// Test seam: with PRE_COMPUTER_DRY_INPUT=1 nothing is sent to the pointer or
// keyboard and no screen is captured — calls are logged instead.
const DRY_INPUT = process.env.PRE_COMPUTER_DRY_INPUT === '1';
const _dryLog = [];

async function helperInput(req) {
  const res = await ui.call(req, { timeout: 30000 });
  if (!res.ok) throw new Error(res.error || 'input failed');
  return res;
}

async function rawMouse(op, x, y) {
  if (DRY_INPUT) { _dryLog.push(['mouse', op, x, y]); return undefined; }
  if (IS_WIN) return win32.mouseAction(op, x, y);
  if (IS_LINUX) return linux.mouseAction(op, x, y);
  if (cliclickPath) {
    const verb = { click: 'c', double_click: 'dc', right_click: 'rc', move: 'm' }[op];
    return run(`${cliclickPath} ${verb}:${x},${y}`);
  }
  const helperOp = { click: 'click', double_click: 'double', right_click: 'right', move: 'move' }[op];
  return helperInput({ cmd: 'mouse', op: helperOp, x, y });
}

async function rawType(text) {
  if (DRY_INPUT) { _dryLog.push(['type', text]); return; }
  const normalized = text.replace(/\\n/g, '\n').replace(/\\r/g, '\r');
  const lines = normalized.split(/\r?\n/);
  if (IS_WIN) {
    for (let li = 0; li < lines.length; li++) {
      if (lines[li].length > 0) win32.typeText(lines[li]);
      if (li < lines.length - 1) win32.pressKey('enter');
    }
  } else if (IS_LINUX) {
    for (let li = 0; li < lines.length; li++) {
      if (lines[li].length > 0) linux.typeText(lines[li]);
      if (li < lines.length - 1) linux.pressKey('enter');
    }
  } else if (cliclickPath) {
    for (let li = 0; li < lines.length; li++) {
      const line = lines[li];
      if (line.length > 0) {
        const chunks = line.length > 5 ? (line.match(/.{1,4}/g) || [line]) : [line];
        const cmd = chunks.map(c => `t:'${c.replace(/'/g, "'\\''")}'`).join(' w:50 ');
        run(`${cliclickPath} ${cmd}`, 30000);
      }
      if (li < lines.length - 1) {
        run(`${cliclickPath} kp:return`, 5000);
        await sleep(100);
      }
    }
  } else {
    await helperInput({ cmd: 'type', text: normalized });
  }
}

const MAC_KEY_MAP = {
  'enter': 'return', 'return': 'return',
  'tab': 'tab', 'escape': 'esc', 'esc': 'esc',
  'space': 'space', 'delete': 'delete', 'backspace': 'delete',
  'forward-delete': 'fwd-delete', 'fwd-delete': 'fwd-delete',
  'up': 'arrow-up', 'down': 'arrow-down',
  'left': 'arrow-left', 'right': 'arrow-right',
  'arrow-up': 'arrow-up', 'arrow-down': 'arrow-down',
  'arrow-left': 'arrow-left', 'arrow-right': 'arrow-right',
  'home': 'home', 'end': 'end',
  'page-up': 'page-up', 'page-down': 'page-down',
  'pageup': 'page-up', 'pagedown': 'page-down',
  'f1': 'f1', 'f2': 'f2', 'f3': 'f3', 'f4': 'f4',
  'f5': 'f5', 'f6': 'f6', 'f7': 'f7', 'f8': 'f8',
  'f9': 'f9', 'f10': 'f10', 'f11': 'f11', 'f12': 'f12',
  'f13': 'f13', 'f14': 'f14', 'f15': 'f15', 'f16': 'f16',
  'mute': 'mute', 'volume-up': 'volume-up', 'volume-down': 'volume-down',
  'play-pause': 'play-pause', 'play-next': 'play-next', 'play-previous': 'play-previous',
};

async function rawKey(key) {
  if (DRY_INPUT) { _dryLog.push(['key', key]); return undefined; }
  if (IS_WIN) {
    // On Windows, map cmd → ctrl (most shortcuts)
    const winKey = key.replace(/\bcmd\b/gi, 'ctrl').replace(/\bcommand\b/gi, 'ctrl').replace(/\boption\b/gi, 'alt');
    return win32.pressKey(winKey);
  }
  if (IS_LINUX) {
    // On Linux, map cmd → ctrl (same as Windows)
    const linuxKey = key.replace(/\bcmd\b/gi, 'ctrl').replace(/\bcommand\b/gi, 'ctrl').replace(/\boption\b/gi, 'alt');
    return linux.pressKey(linuxKey);
  }
  if (!cliclickPath) return helperInput({ cmd: 'key', key });

  const isSpecialKey = (k) => Object.values(MAC_KEY_MAP).includes(k) || /^(num-\d|keys-light|brightness)/.test(k);
  const parts = key.toLowerCase().split('+').map(s => s.trim());
  if (parts.length > 1) {
    const modifiers = [];
    let mainKey = parts[parts.length - 1];
    for (let i = 0; i < parts.length - 1; i++) {
      const mod = parts[i];
      if (mod === 'cmd' || mod === 'command') modifiers.push('cmd');
      else if (mod === 'ctrl' || mod === 'control') modifiers.push('ctrl');
      else if (mod === 'alt' || mod === 'option') modifiers.push('alt');
      else if (mod === 'shift') modifiers.push('shift');
    }
    mainKey = MAC_KEY_MAP[mainKey] || mainKey;
    const modStr = modifiers.join(',');
    const keyCmd = isSpecialKey(mainKey) ? `kp:${mainKey}` : `t:${mainKey}`;
    return run(`${cliclickPath} kd:${modStr} ${keyCmd} ku:${modStr}`);
  }
  const mapped = MAC_KEY_MAP[key.toLowerCase()] || key.toLowerCase();
  return run(isSpecialKey(mapped) ? `${cliclickPath} kp:${mapped}` : `${cliclickPath} t:${mapped}`);
}

// ── Safety ─────────────────────────────────────────────────────────────────

async function readCursor() {
  try {
    if (DRY_INPUT) {
      // Tests: the real pointer stays out of it on every platform; the
      // substituted helper says where the pointer "is"
      const res = await ui.call({ cmd: 'mouse', op: 'cursor' }, { timeout: 4000 });
      return res.ok ? { x: res.x, y: res.y } : null;
    }
    if (IS_WIN) {
      const out = execFileSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command',
        "Add-Type -AssemblyName System.Windows.Forms; $p=[System.Windows.Forms.Cursor]::Position; Write-Output ('{0},{1}' -f $p.X,$p.Y)"],
      { encoding: 'utf-8', timeout: 8000, windowsHide: true }).trim();
      const m = out.match(/^(-?\d+),(-?\d+)$/);
      return m ? { x: +m[1], y: +m[2] } : null;
    }
    if (IS_LINUX) {
      const out = execFileSync('xdotool', ['getmouselocation', '--shell'], { encoding: 'utf-8', timeout: 3000, stdio: ['ignore', 'pipe', 'ignore'] });
      const mx = out.match(/X=(-?\d+)/);
      const my = out.match(/Y=(-?\d+)/);
      return mx && my ? { x: +mx[1], y: +my[1] } : null;
    }
    if (ui.isAvailable()) {
      const res = await ui.call({ cmd: 'mouse', op: 'cursor' }, { timeout: 4000 });
      return res.ok ? { x: res.x, y: res.y } : null;
    }
    if (cliclickPath) {
      const m = run(`${cliclickPath} p:`).match(/(-?\d+),\s*(-?\d+)/);
      return m ? { x: +m[1], y: +m[2] } : null;
    }
  } catch {}
  return null;
}

async function failsafeTripped() {
  if (_halted) return true;
  if (!ui.loadPolicy().failsafe) return false;
  const now = Date.now();
  if (now - _cursorCheckedAt < (IS_WIN ? 2500 : 600)) return false;
  _cursorCheckedAt = now;
  const pos = await readCursor();
  if (pos && pos.x >= 0 && pos.y >= 0 && pos.x <= 2 && pos.y <= 2) _halted = true;
  return _halted;
}

/** A new request from the user re-arms desktop control. */
function resetSafety() {
  _halted = false;
  _cursorCheckedAt = 0;
}

/**
 * Ask before a risky step. Returns an error string when the step must not
 * run, or null to go ahead.
 */
async function gate(step, ctx) {
  const risk = ui.classifyRisk(step);
  if (risk.level === 'allow') return null;
  if (risk.level === 'block') return `Not allowed: ${risk.reason}.`;
  if (!ctx || typeof ctx.confirm !== 'function') return null;
  const approved = await ctx.confirm({ reason: risk.reason, summary: step.summary || '', app: step.app || '' });
  if (approved) return null;
  return `The user did not approve this step (${risk.reason}). Do not retry it — tell the user what you were about to do and ask how to proceed.`;
}

// ── Looking ────────────────────────────────────────────────────────────────

function helperError(res) {
  if (!res) return 'element control failed';
  switch (res.code) {
    case 'not_trusted':
      return 'PRE is not yet allowed to control this computer. Ask the user to open System Settings → Privacy & Security → Accessibility and enable the app that runs PRE (their terminal, or node), then try again. Until then use action=screenshot.';
    case 'no_app': {
      const running = Array.isArray(res.running) && res.running.length ? ` Running: ${res.running.slice(0, 24).join(', ')}.` : '';
      return `${res.error || 'That app is not running.'}${running} Use action=open to launch an app.`;
    }
    case 'no_item':
      return `${res.error || 'No such menu item.'}${Array.isArray(res.available) && res.available.length ? ` Available: ${res.available.slice(0, 40).join(', ')}.` : ''}`;
    case 'stale':
      return 'That element is no longer on screen. Use action=see for the current elements.';
    default:
      return res.error || `element control failed (${res.code || 'unknown'})`;
  }
}

/**
 * Read the target app's interface and number its elements.
 * opts.sticky — with no named target, stay on the app of the previous look.
 */
async function look(opts = {}) {
  const req = { cmd: 'snapshot' };
  if (_targetApp) {
    req.app = _targetApp;
    if (_targetPid) req.pid = _targetPid;
  } else if (opts.sticky && _snap && _snap.app && _snap.app.pid) {
    req.pid = _snap.app.pid;
  }
  const pinned = opts.window || _targetWindow;
  if (pinned) req.window = pinned;
  if (opts.max) req.max = opts.max;

  let res = await ui.call(req);
  if (!res.ok && res.code === 'no_app' && req.pid && req.app) {
    _targetPid = null;
    delete req.pid;
    res = await ui.call(req);
  }
  if (!res.ok && req.window && (res.code === 'no_window' || res.code === 'stale')) {
    _targetWindow = null;
    delete req.window;
    res = await ui.call(req);
  }
  if (res.ok) {
    if (!Array.isArray(res.elements)) res.elements = [];
    _refs.assign(res);
    _snap = res;
    _snapAt = Date.now();
    _snapDirty = false;
    if (_targetApp && res.app && res.app.pid) _targetPid = res.app.pid;
    // Windows and macOS helpers name the app the way the pointer backend wants it.
    if (_targetApp && res.app && res.app.name && !IS_LINUX) _targetApp = res.app.name;
  }
  return res;
}

function isSparse(snap) {
  // An app with no window is not "hard to read" — there is just nothing open.
  if (snap.root === 'none') return false;
  const interactive = (snap.elements || []).filter((el) => ui.INTERACTIVE.has(el.k)).length;
  if (interactive === 0) return true;
  // A small dialog with two buttons is complete; a big window with two is
  // probably drawing its content itself (canvas, game, custom toolkit).
  const f = snap.window && snap.window.frame;
  const big = !f || f.length < 4 || snap.frames === false || f[2] * f[3] > 200000;
  return interactive < 3 && big;
}

function noWindowHint(snap) {
  return snap.root === 'none'
    ? '\nNothing is open in this app. Use action=menu (for example path="File > New") to open a window.'
    : '';
}

function isNumericRef(ref) {
  // "[12]" and #12 always mean an element number; a bare 12 may be a label.
  return /^(\[#?\d+\]|#\d+)$/.test(String(ref).trim());
}

/** Turn what the model passed as `element` into { el, snap } or { error }. */
async function locate(ref) {
  if (ref === undefined || ref === null || ref === '') {
    return { error: 'element required — a number from action=see, or the element\'s label.' };
  }
  const numeric = isNumericRef(ref) || /^\d+$/.test(String(ref).trim()) || /^\[#?\d+\]\s+/.test(String(ref).trim());
  if (!_snap) {
    if (numeric || typeof ref === 'number') return { error: 'Element numbers come from action=see. Look at the app first (action=see, or action=open with app), then use the numbers it lists.' };
    if (!_targetApp) return { error: 'Say which app first: action=open app="Name", or action=see.' };
  }
  let snap = _snap;
  if (!snap || (!numeric && (_snapDirty || Date.now() - _snapAt > 2500))) {
    const res = await look({ sticky: true });
    if (!res.ok) return { error: helperError(res) };
    snap = res;
  }
  let hit = ui.findElement(snap, ref);
  if (hit.error && !numeric && !/elements match/.test(hit.error) && Date.now() - _snapAt > 300) {
    // The window may have changed since the last look.
    const res = await look({ sticky: true });
    if (res.ok) {
      snap = res;
      hit = ui.findElement(snap, ref);
    }
  }
  if (hit.error) return { error: hit.error };
  return { el: hit.el, snap };
}

function ident(el, snap) {
  const req = { path: el.p, role: el.r || '', name: el.n || '' };
  if (snap.app) {
    if (snap.app.pid) req.pid = snap.app.pid;
    if (snap.app.name) req.app = snap.app.name;
  }
  if (snap.window) {
    if (snap.window.title) req.window = snap.window.title;
    if (Number.isInteger(snap.window.index)) req.windowIndex = snap.window.index;
  }
  return req;
}

/** Run a helper command against one element, re-finding it once if it moved. */
async function onElement(cmd, el, snap, extra = {}) {
  let res = await ui.call({ cmd, ...ident(el, snap), ...extra });
  if (!res.ok && res.code === 'stale' && el.n) {
    const fresh = await look({ sticky: true });
    if (fresh.ok) {
      const matches = tree => tree.elements.filter(e => e.k === el.k && e.r === el.r && ui.norm(e.n) === ui.norm(el.n));
      const same = snap.app?.pid && snap.app.pid === fresh.app?.pid && snap.window && fresh.window &&
        snap.window.title === fresh.window.title && snap.window.index === fresh.window.index;
      const found = matches(fresh);
      if (same && matches(snap).length === 1 && found.length === 1) {
        res = await ui.call({ cmd, ...ident(found[0], fresh), ...extra });
        // A coordinate fallback would use the original, now stale rectangle.
        if (!res.ok && ['no_action','bad_request','unsupported'].includes(res.code)) return {ok:false,code:'stale'};
      }
    }
  }
  return res;
}

function centerOf(el, snap) {
  if (!el || !el.f || el.f.length < 4 || (snap && snap.frames === false)) return null;
  if (el.f[2] <= 0 || el.f[3] <= 0) return null;
  return { x: Math.round(el.f[0] + el.f[2] / 2), y: Math.round(el.f[1] + el.f[3] / 2) };
}

/** Press an element through the accessibility API, or with the pointer if it has no action. */
async function pressOrClick(el, snap, mode = 'click') {
  if (mode === 'click') {
    const res = await onElement('act', el, snap, { action: 'press' });
    if (res.ok) return { how: res.did || 'press' };
    if (res.code !== 'no_action') return { error: helperError(res) };
  } else if (mode === 'right_click') {
    const res = await onElement('act', el, snap, { action: 'show_menu' });
    if (res.ok) return { how: 'menu' };
    if (!['no_action', 'bad_request', 'unsupported'].includes(res.code)) return { error: helperError(res) };
  }
  const pt = centerOf(el, snap);
  if (!pt) {
    return { error: `${ui.describe(el)} cannot be activated directly and its position is not known here. Use action=screenshot and click by x,y coordinates.` };
  }
  await focusTarget(snap);
  await rawMouse(mode, pt.x, pt.y);
  return { how: 'pointer' };
}

/** Wait for the interface to react, then look again. */
async function settleAndLook(before, settle = 300) {
  await sleep(settle);
  let after = await look({ sticky: true });
  if (after.ok && before) {
    const diff = ui.diffSnapshots(before, after);
    if (diff.sameWindow && diff.total === 0) {
      await sleep(450);
      after = await look({ sticky: true });
    }
  }
  return after;
}

function changesText(before, after) {
  if (!after || !after.ok) return after ? `(${helperError(after)})` : '';
  if (after.root === 'none') return `${after.app && after.app.name ? after.app.name : 'The app'} has no open window now.`;
  return ui.formatChanges(before, after);
}

function truthy(value) {
  if (typeof value === 'boolean') return value;
  if (typeof value === 'number') return value !== 0;
  return /^(true|on|yes|1|checked|check|enable|enabled)$/i.test(String(value).trim());
}

// ── Element actions ────────────────────────────────────────────────────────

async function seeAction(args) {
  if (args.window !== undefined) _targetWindow = args.window ? String(args.window) : null;
  let snap = await look({ max: args.filter ? 400 : undefined });
  if (!snap.ok) return { error: helperError(snap) };
  if (isSparse(snap)) {
    // Some apps build their tree only after first being asked.
    await sleep(500);
    const again = await look({ max: args.filter ? 400 : undefined });
    if (again.ok) snap = again;
  }
  if (args.app) await focusTarget(snap);
  let text = ui.formatOutline(snap, { filter: args.filter }) + noWindowHint(snap);
  const sparse = isSparse(snap);
  if (snap.frames === false) text += '\n(Positions are not reported by this app: element actions work, pointer fallbacks need a screenshot.)';
  if (!_targetApp) text += '\n(This is the frontmost app. For another: action=open app="Name"; action=apps lists what is running.)';
  return { text, needsEyes: sparse, summary: `Looked at ${snap.app && snap.app.name ? snap.app.name : 'the screen'}` };
}

async function openAction(args, ctx) {
  const name = String(args.app || args.target || args.name || args.text || '').trim();
  if (!name) return { error: 'app required — e.g. action=open app="TextEdit"' };
  const refusal = await gate({ verb: 'open', app: name, summary: `open ${name}` }, ctx);
  if (refusal) return { error: refusal };

  setTargetApp(name);
  _targetWindow = args.window ? String(args.window) : null;
  let snap = await look();
  let launched = false;
  if (!snap.ok && snap.code === 'no_app') {
    if (!platform.openTarget(name)) return { error: `Could not open "${name}". ${helperError(snap)}` };
    launched = true;
    const deadline = Date.now() + 12000;
    do {
      await sleep(500);
      snap = await look();
    } while (!(snap.ok && snap.root !== 'none' && snap.elements.length) && Date.now() < deadline && !(ctx.signal && ctx.signal.aborted));
  }
  if (!snap.ok) return { error: launched ? `${name} was started but is not answering yet (${helperError(snap)}). Try action=see app="${name}" in a moment.` : helperError(snap) };
  await focusTarget(snap);
  if (isSparse(snap)) {
    await sleep(600);
    const again = await look();
    if (again.ok) snap = again;
  }
  _lastRecordable = { action: 'open', app: name };
  const sparse = isSparse(snap);
  let text = `${launched ? 'Opened' : 'Switched to'} ${snap.app.name}.\n${ui.formatOutline(snap)}${noWindowHint(snap)}`;
  return { text, needsEyes: sparse, summary: `${launched ? 'Opened' : 'Switched to'} ${snap.app.name}` };
}

async function appsAction() {
  const res = await ui.call({ cmd: 'apps' });
  if (!res.ok) return { error: helperError(res) };
  const lines = (res.apps || []).slice(0, 60).map((app) => {
    const wins = (app.windows || []).filter(Boolean).slice(0, 4).map((t) => `"${ui.trunc(t, 50)}"`);
    const front = app.active || (res.front && res.front === app.name) ? ' (frontmost)' : '';
    return `- ${app.name}${front}${wins.length ? ` — ${wins.join(', ')}` : ''}`;
  });
  return { text: `Running apps:\n${lines.join('\n') || '(none found)'}`, noView: true, summary: 'Listed running apps' };
}

async function clickAction(args, ctx, mode) {
  const found = await locate(args.element);
  if (found.error) return found;
  const { el, snap } = found;
  const verb = mode === 'double_click' ? 'Double-clicked' : mode === 'right_click' ? 'Right-clicked' : 'Clicked';
  if (el.e === false) return { error: `${ui.describe(el)} is disabled right now.` };
  const refusal = await gate({ verb: 'press', label: el.n, kind: el.k, app: snap.app && snap.app.name, summary: `${verb.toLowerCase().replace('ed', '')} ${ui.describe(el)}` }, ctx);
  if (refusal) return { error: refusal };
  const done = await pressOrClick(el, snap, mode);
  if (done.error) return done;
  _snapDirty = true;
  _lastRecordable = { action: mode, element: el.n ? `${el.k}:${el.n}` : args.element };
  return { summary: `${verb} ${ui.describe(el)}.`, frame: el.f, before: snap };
}

async function typeAction(args, ctx) {
  const text = args.text === undefined || args.text === null ? '' : String(args.text);
  const found = await locate(args.element);
  if (found.error) return found;
  const { el, snap } = found;
  const submit = truthy(args.submit || false);
  const clear = args.clear === undefined ? true : truthy(args.clear);
  if (!text && !submit && !clear) return { error: 'text required' };
  if (el.e === false) return { error: `${ui.describe(el)} is disabled right now.` };
  const refusal = await gate({ verb: 'type', label: el.n, kind: el.k, app: snap.app && snap.app.name, summary: `type into ${ui.describe(el)}` }, ctx);
  if (refusal) return { error: refusal };

  const textual = el.k === 'field' || el.k === 'secure' || el.k === 'combo';
  let res = await onElement('fill', el, snap, { text, clear, submit });
  if (!res.ok && !textual && (res.code === 'no_action' || res.code === 'unsupported')) {
    // Never fall back to clicking and typing on something that is not a text
    // field — that would press the button or open the menu instead.
    const fields = (snap.elements || []).filter((e) => e.k === 'field' || e.k === 'combo').slice(0, 8).map((e) => ui.lineOf(e));
    return { error: `${ui.describe(el)} is not a text field.${fields.length ? ` Text fields here: ${fields.join('; ')}.` : ' Use action=see to find one.'}` };
  }
  if (!res.ok && (res.code === 'no_action' || res.code === 'unsupported')) {
    // No direct text access: click into it and use the keyboard.
    const pressed = await pressOrClick(el, snap, 'click');
    if (pressed.error) return pressed;
    await focusTarget(snap);
    await sleep(150);
    if (clear && el.v) {
      await rawKey(IS_MAC ? 'cmd+a' : 'ctrl+a');
      await rawKey('delete');
    }
    if (text) await rawType(text);
    if (submit) await rawKey('return');
    res = { ok: true, did: 'keyboard', submitted: true };
  }
  if (!res.ok) return { error: helperError(res) };
  if (submit && res.submitted === false) {
    await focusTarget(snap);
    await rawKey('return');
  }
  _snapDirty = true;
  _lastRecordable = { action: 'type', element: el.n ? `${el.k}:${el.n}` : args.element, text, submit, clear };

  const shown = el.k === 'secure' ? '(hidden text)' : `"${ui.trunc(text, 60)}"`;
  let summary = `Typed ${shown} into ${ui.describe(el)}${submit ? ' and pressed Enter' : ''}.`;
  if (el.k !== 'secure' && text && typeof res.value === 'string' && !submit) {
    const flat = (s) => s.replace(/\s+/g, ' ').trim();
    if (!flat(res.value).includes(flat(text).slice(0, 24))) summary += ` The field now reads "${ui.trunc(res.value, 80)}".`;
  }
  return { summary, frame: el.f, before: snap };
}

async function setAction(args, ctx) {
  const found = await locate(args.element);
  if (found.error) return found;
  const { el, snap } = found;
  const raw = args.value !== undefined ? args.value : args.text;
  if (el.e === false) return { error: `${ui.describe(el)} is disabled right now.` };

  if (el.k === 'checkbox' || el.k === 'switch' || el.k === 'radio') {
    const want = raw === undefined || raw === null || raw === '' ? undefined : truthy(raw);
    const refusal = await gate({ verb: 'press', label: el.n, kind: el.k, app: snap.app && snap.app.name, summary: `change ${ui.describe(el)}` }, ctx);
    if (refusal) return { error: refusal };
    let res = await onElement('act', el, snap, want === undefined ? { action: 'toggle' } : { action: 'toggle', value: want });
    if (!res.ok && res.code === 'no_action') {
      const pressed = await pressOrClick(el, snap, 'click');
      if (pressed.error) return pressed;
      res = { ok: true, did: 'pointer' };
    }
    if (!res.ok) return { error: helperError(res) };
    _snapDirty = true;
    _lastRecordable = { action: 'set', element: `${el.k}:${el.n}`, value: want };
    const word = want === undefined ? 'Toggled' : want ? 'Turned on' : 'Turned off';
    const summary = res.did === 'already' ? `${ui.describe(el)} was already ${want ? 'on' : 'off'}.` : `${word} ${ui.describe(el)}.`;
    return { summary, frame: el.f, before: snap };
  }

  if (el.k === 'slider' || el.k === 'stepper') {
    if (raw === undefined || raw === null || raw === '') return { error: 'value required' };
    const res = await onElement('act', el, snap, { action: 'set_value', value: String(raw) });
    if (!res.ok) return { error: helperError(res) };
    _snapDirty = true;
    _lastRecordable = { action: 'set', element: `${el.k}:${el.n}`, value: raw };
    return { summary: `Set ${ui.describe(el)} to ${res.value !== undefined ? res.value : raw}.`, frame: el.f, before: snap };
  }

  if (el.k === 'disclosure' || typeof el.x === 'boolean') {
    const want = raw === undefined || raw === null || raw === '' ? !el.x : truthy(raw);
    const res = await onElement('act', el, snap, { action: want ? 'expand' : 'collapse' });
    if (!res.ok) return { error: helperError(res) };
    _snapDirty = true;
    _lastRecordable = { action: 'set', element: `${el.k}:${el.n}`, value: want };
    return { summary: `${want ? 'Expanded' : 'Collapsed'} ${ui.describe(el)}.`, frame: el.f, before: snap };
  }

  if (el.k === 'field' || el.k === 'secure' || el.k === 'combo') {
    return typeAction({ ...args, text: raw === undefined || raw === null ? '' : String(raw) }, ctx);
  }
  return { error: `set does not apply to a ${el.k}. Use click, or select for lists and pop-ups.` };
}

async function selectAction(args, ctx) {
  const option = args.option !== undefined ? args.option : (args.value !== undefined ? args.value : args.text);
  if (option === undefined || option === null || option === '') return clickAction(args, ctx, 'click');
  const found = await locate(args.element);
  if (found.error) return found;
  const { el, snap } = found;
  if (el.e === false) return { error: `${ui.describe(el)} is disabled right now.` };

  // Already open (its items are listed under it)? Pick straight away.
  const listed = (snap.elements || []).filter((e) => e.num !== el.num && e.p.startsWith(`${el.p}.`) && (e.k === 'menuitem' || e.k === 'row'));
  if (listed.length) {
    const direct = ui.findElement({ elements: listed }, option);
    if (direct.el) {
      const refusal = await gate({ verb: 'select', label: direct.el.n, kind: direct.el.k, app: snap.app && snap.app.name, summary: `choose ${ui.describe(direct.el)}` }, ctx);
      if (refusal) return { error: refusal };
      const done = await pressOrClick(direct.el, snap, 'click');
      if (done.error) return done;
      _snapDirty = true;
      _lastRecordable = { action: 'select', element: el.n ? `${el.k}:${el.n}` : args.element, option: String(option) };
      return { summary: `Chose "${ui.trunc(direct.el.n, 60)}" in ${ui.describe(el)}.`, frame: el.f, before: snap };
    }
  }

  // Open the pop-up or list, then pick the option that appears.
  let opened = await onElement('act', el, snap, { action: 'press' });
  if (!opened.ok && opened.code === 'no_action') opened = await onElement('act', el, snap, { action: 'expand' });
  if (!opened.ok) {
    const pressed = await pressOrClick(el, snap, 'click');
    if (pressed.error) return pressed;
  }
  await sleep(350);
  const after = await look({ sticky: true });
  if (!after.ok) return { error: helperError(after) };
  const known = new Set((snap.elements || []).map((e) => e.num));
  const fresh = (after.elements || []).filter((e) => !known.has(e.num));
  let hit = ui.findElement({ elements: fresh }, option);
  if (hit.error) hit = ui.findElement({ elements: (after.elements || []).filter((e) => e.num !== el.num && ui.INTERACTIVE.has(e.k)) }, option);
  if (hit.error) {
    const offered = fresh.filter((e) => e.n).slice(0, 20).map((e) => `"${ui.trunc(e.n, 40)}"`).join(', ');
    // Close what was opened so the next step starts from a clean window.
    let closed = false;
    try {
      // Only when something did open: Escape in a plain text view means "complete this word".
      if (!fresh.length) closed = true;
      else if (IS_MAC && after.app && after.app.pid) closed = !!(await ui.call({ cmd: 'key', key: 'escape', pid: after.app.pid }, { timeout: 5000 })).ok;
      else { await focusTarget(after); await rawKey('escape'); closed = true; }
    } catch {}
    _snapDirty = true;
    return { error: `${ui.describe(el)} has no option "${option}".${offered ? ` It offers: ${offered}.` : ''}${closed ? '' : ' It may still be open — use action=see.'}` };
  }
  const refusal = await gate({ verb: 'select', label: hit.el.n, kind: hit.el.k, app: after.app && after.app.name, summary: `choose ${ui.describe(hit.el)}` }, ctx);
  if (refusal) return { error: refusal };
  const done = await pressOrClick(hit.el, after, 'click');
  if (done.error) return done;
  _snapDirty = true;
  _lastRecordable = { action: 'select', element: el.n ? `${el.k}:${el.n}` : args.element, option: String(option) };
  return { summary: `Chose "${ui.trunc(hit.el.n, 60)}" in ${ui.describe(el)}.`, frame: el.f, before: snap };
}

async function menuAction(args, ctx) {
  if (!_snap && !_targetApp) return { error: 'Say which app first: action=open app="Name", or action=see.' };
  const menuPath = ui.parseMenuPath(args.path !== undefined ? args.path : (args.menu !== undefined ? args.menu : args.text));
  const before = _snap;
  const req = { cmd: 'menu', path: menuPath };
  if (_targetApp) req.app = _targetApp;
  if (_targetPid) req.pid = _targetPid;
  else if (!_targetApp && _snap && _snap.app && _snap.app.pid) req.pid = _snap.app.pid;
  const appName = (_snap && _snap.app && _snap.app.name) || _targetApp || '';

  if (menuPath.length) {
    const refusal = await gate({ verb: 'menu', label: menuPath[menuPath.length - 1], app: appName, summary: `choose ${menuPath.join(' > ')}` }, ctx);
    if (refusal) return { error: refusal };
  }
  // Menu items are enabled against the active app.
  await focusTarget();
  const res = await ui.call(req);
  if (!res.ok) return { error: helperError(res) };
  if (!menuPath.length) {
    return { text: `Menus: ${(res.menus || []).join(', ') || '(none)'}`, summary: 'Listed menus', noView: true };
  }
  if (res.did === 'list') {
    return { text: `Items in ${menuPath.join(' > ')}: ${(res.items || []).join(', ') || '(none)'}`, summary: `Listed ${menuPath.join(' > ')}`, noView: true };
  }
  _snapDirty = true;
  _lastRecordable = { action: 'menu', path: menuPath.join(' > ') };
  return { summary: `Chose ${menuPath.slice(0, -1).concat(res.item || menuPath[menuPath.length - 1]).join(' > ')}.`, before, settle: 450 };
}

async function readAction(args) {
  if (args.element !== undefined && args.element !== null && args.element !== '') {
    const found = await locate(args.element);
    if (found.error) return found;
    const { el, snap } = found;
    if (el.k === 'secure') return { error: 'Password fields cannot be read.' };
    const res = await onElement('act', el, snap, { action: 'info', maxValue: 8000 });
    if (!res.ok) return { error: helperError(res) };
    const value = typeof res.value === 'string' && res.value ? res.value : (el.v || el.n || '');
    return { text: `${ui.describe(el)}:\n${value || '(empty)'}`, frame: el.f, summary: `Read ${ui.describe(el)}` };
  }
  if (!_snap && !_targetApp) return { error: 'Say which app first: action=open app="Name", or action=see.' };
  const snap = await look({ sticky: true, max: 400 });
  if (!snap.ok) return { error: helperError(snap) };
  const parts = [];
  let fetched = 0;
  for (const el of snap.elements) {
    if (el.k === 'secure') continue;
    if (el.k === 'heading' && el.n) parts.push(`# ${el.n}`);
    else if ((el.k === 'text' || el.k === 'link' || el.k === 'row') && el.n) parts.push(el.n);
    else if ((el.k === 'field' || el.k === 'combo') && (el.v || el.n)) {
      let value = el.v || '';
      if (value.length >= 150 && fetched < 3) {
        // Long text is shortened in a look — fetch the whole thing.
        fetched++;
        const full = await onElement('act', el, snap, { action: 'info', maxValue: 8000 });
        if (full.ok && typeof full.value === 'string' && full.value) value = full.value;
      }
      parts.push(el.n && value ? `${el.n}: ${value}` : (value || el.n));
    }
  }
  const lines = parts.filter((line, i) => line && line !== parts[i - 1]);
  let body = lines.join('\n');
  if (body.length > 8000) body = `${body.slice(0, 8000)}\n… (cut — use read with element for one field)`;
  const title = snap.window && snap.window.title ? ` — ${snap.window.title}` : '';
  return { text: `${snap.app && snap.app.name ? snap.app.name : 'Window'}${title}\n${body || '(no readable text in this window)'}`, summary: 'Read the window text' };
}

async function waitAction(args, ctx) {
  const target = args.for !== undefined ? args.for : (args.element !== undefined ? args.element : args.text);
  const hasTarget = target !== undefined && target !== null && target !== '';
  const rawSeconds = parseFloat(args.seconds !== undefined ? args.seconds : args.timeout);
  const seconds = Math.max(0.2, Math.min(30, Number.isFinite(rawSeconds) ? rawSeconds : (hasTarget ? 10 : 1)));
  const before = _snap;
  const aborted = () => !!(ctx.signal && ctx.signal.aborted);

  if (!hasTarget || !ui.isAvailable()) {
    const until = Date.now() + seconds * 1000;
    while (Date.now() < until && !aborted()) await sleep(Math.min(250, until - Date.now()));
    // With nothing being watched there is nothing to report on.
    if (!ui.isAvailable() || (!_snap && !_targetApp)) return { text: `Waited ${seconds}s.`, summary: `Waited ${seconds}s`, noView: true };
    return { summary: `Waited ${seconds}s.`, before, settle: 0 };
  }
  if (!_snap && !_targetApp) return { error: 'Say which app first: action=open app="Name", or action=see.' };
  const gone = truthy(args.gone || false);
  const started = Date.now();
  const deadline = started + seconds * 1000;
  let met = false;
  while (!aborted()) {
    const snap = await look({ sticky: true });
    const present = snap.ok && !!ui.findElement(snap, target, { labelOnly: true }).el;
    if (present !== gone) { met = true; break; }
    if (Date.now() >= deadline) break;
    await sleep(500);
  }
  const took = ((Date.now() - started) / 1000).toFixed(1);
  const what = `"${ui.trunc(String(target), 60)}"`;
  const summary = met
    ? `${what} ${gone ? 'is gone' : 'appeared'} after ${took}s.`
    : `Timed out after ${took}s — ${what} ${gone ? 'is still there' : 'did not appear'}.`;
  return { summary, before, settle: 0 };
}

async function focusAction(args) {
  const found = await locate(args.element);
  if (found.error) return found;
  const { el, snap } = found;
  const res = await onElement('act', el, snap, { action: 'focus' });
  if (!res.ok) {
    if (res.code !== 'no_action') return { error: helperError(res) };
    const pressed = await pressOrClick(el, snap, 'click');
    if (pressed.error) return pressed;
  }
  _snapDirty = true;
  return { summary: `Focused ${ui.describe(el)}.`, frame: el.f, before: snap };
}

async function scrollToAction(args) {
  const found = await locate(args.element);
  if (found.error) return found;
  const { el, snap } = found;
  const res = await onElement('act', el, snap, { action: 'scroll_to' });
  if (!res.ok) {
    return { error: res.code === 'no_action' || res.code === 'bad_request'
      ? `${ui.describe(el)} cannot be scrolled into view directly — use scroll with direction instead.`
      : helperError(res) };
  }
  _snapDirty = true;
  return { summary: `Scrolled ${ui.describe(el)} into view.`, frame: el.f, before: snap };
}

const ELEMENT_ONLY = new Set(['see', 'open', 'apps', 'menu', 'select', 'set', 'read', 'wait', 'focus']);

function hasElement(args) {
  return args.element !== undefined && args.element !== null && args.element !== '';
}

function isElementAction(args) {
  return ELEMENT_ONLY.has(args.action) || (hasElement(args) && ['click', 'double_click', 'right_click', 'type', 'scroll'].includes(args.action));
}

async function doElementAction(args, ctx) {
  // `app` on any step retargets, so one call can name where it acts.
  if (args.app && args.action !== 'open' && args.action !== 'apps' && ui.norm(args.app) !== ui.norm(_targetApp)) {
    setTargetApp(String(args.app));
  }
  switch (args.action) {
    case 'see': return seeAction(args);
    case 'open': return openAction(args, ctx);
    case 'apps': return appsAction();
    case 'click': return clickAction(args, ctx, 'click');
    case 'double_click': return clickAction(args, ctx, 'double_click');
    case 'right_click': return clickAction(args, ctx, 'right_click');
    case 'type': return typeAction(args, ctx);
    case 'set': return setAction(args, ctx);
    case 'select': return selectAction(args, ctx);
    case 'menu': return menuAction(args, ctx);
    case 'read': return readAction(args);
    case 'wait': return waitAction(args, ctx);
    case 'focus': return hasElement(args) ? focusAction(args) : openAction(args, ctx);
    case 'scroll': return scrollToAction(args);
    default: return { error: `unknown action '${args.action}'` };
  }
}

/** One element-level step. Returns { error } or { text, summary, frame?, needsEyes?, noView? }. */
async function elementAction(args, ctx) {
  const r = await doElementAction(args, ctx);
  if (r.error || r.text !== undefined) return r;
  if (ctx.batch) {
    await sleep(r.settle === undefined ? 250 : Math.min(r.settle, 250));
    r.text = r.summary;
    return r;
  }
  const after = await settleAndLook(r.before, r.settle === undefined ? 300 : r.settle);
  r.text = `${r.summary}\n${changesText(r.before, after)}`.trim();
  return r;
}

// ── Batches ────────────────────────────────────────────────────────────────

const MAX_BATCH_STEPS = 15;

async function runBatch(args, ctx) {
  let steps = args.steps;
  if (typeof steps === 'string') {
    try { steps = JSON.parse(steps); } catch { return { error: 'steps must be a list of actions, e.g. [{"action":"click","element":"New"},{"action":"type","element":"Title","text":"Hello"}]' }; }
  }
  if (!Array.isArray(steps) || !steps.length) return { error: 'steps required — a list of actions to run in order' };
  if (steps.length > MAX_BATCH_STEPS) return { error: `too many steps (${steps.length}); the limit is ${MAX_BATCH_STEPS} per call` };
  // `app` beside the steps says where the whole batch acts.
  if (args.app && ui.isAvailable() && ui.norm(args.app) !== ui.norm(_targetApp)) setTargetApp(String(args.app));

  const before = _snap;
  const lines = [];
  const recorded = [];
  let frame = null;
  let failedAt = -1;

  for (let i = 0; i < steps.length; i++) {
    if (ctx.signal && ctx.signal.aborted) { lines.push(`${i + 1}. Stopped by the user.`); failedAt = i; break; }
    if (await failsafeTripped()) { lines.push(`${i + 1}. ${FAILSAFE_MESSAGE}`); failedAt = i; break; }
    const step = normalizeArgs(steps[i]);
    let r;
    if (!step.action) r = { error: 'action required' };
    else if (step.action === 'run') r = { error: 'run cannot be nested' };
    else if (step.action === 'screenshot') r = { summary: 'Screenshot skipped inside a batch.' };
    else {
      // A step whose input layer throws (the pointer helper failing, say) is
      // reported as that step's failure, keeping the account of earlier steps.
      try {
        if (isElementAction(step)) {
          if (!ui.isAvailable()) r = { error: `element control is unavailable (${ui.unavailableReason()})` };
          else r = await elementAction(step, { ...ctx, batch: true });
        } else r = await pixelStep(step, ctx);
      } catch (err) {
        r = { error: String((err && (err.stderr || err.message)) || 'failed').trim().split('\n')[0] };
      }
    }
    if (r.error) { lines.push(`${i + 1}. Error: ${r.error}`); failedAt = i; break; }
    lines.push(`${i + 1}. ${String(r.summary || r.text || step.action).split('\n')[0]}`);
    if (r.frame) frame = r.frame;
    if (_lastRecordable) recorded.push(_lastRecordable);
    _lastRecordable = null;
  }

  if (failedAt >= 0 && failedAt < steps.length - 1) lines.push(`Stopped at step ${failedAt + 1}; the remaining ${steps.length - failedAt - 1} step(s) were not run.`);
  _lastRecordable = recorded.length ? { action: 'run', steps: recorded } : null;

  let tail = '';
  if (ui.isAvailable() && (_snap || _targetApp)) {
    const after = await settleAndLook(before, 300);
    tail = `\n\n${changesText(before, after)}`;
  }
  return { text: `${lines.join('\n')}${tail}`, frame, failed: failedAt >= 0, summary: `Ran ${failedAt >= 0 ? failedAt : steps.length} of ${steps.length} steps` };
}

// ── Pixel actions (screenshot → coordinates) ───────────────────────────────

/** Best-effort risk check for a pointer click: what is under that point? */
async function guardPoint(sx, sy, ctx, what) {
  if (!ui.isAvailable()) return null;
  let snap = _snap;
  if (!snap || _snapDirty || Date.now() - _snapAt > 5000) {
    // PowerShell start-up makes this too slow to do per click on Windows.
    if (IS_WIN) snap = _snap && !_snapDirty ? _snap : null;
    else {
      const res = await look({ sticky: true });
      snap = res.ok ? res : null;
    }
  }
  if (!snap) return null;
  const el = ui.elementAt(snap, sx, sy);
  return gate({
    verb: 'click', label: el ? el.n : '', kind: el ? el.k : '',
    app: snap.app && snap.app.name,
    summary: el ? `${what} ${ui.describe(el)}` : `${what} at a point in ${snap.app && snap.app.name ? snap.app.name : 'the window'}`,
  }, ctx);
}

async function guardKeyboard(ctx, what) {
  if (!_snap) return null;
  const focused = !_snapDirty ? (_snap.elements || []).find((el) => el.fo) : null;
  return gate({ verb: 'type', kind: focused ? focused.k : '', label: focused ? focused.n : '', app: _snap.app && _snap.app.name, summary: what }, ctx);
}

/**
 * The original coordinate-driven actions. Returns the JSON string the vision
 * loop expects (with a screenshot unless opts.quiet), or an "Error: …" string.
 */
async function pixelAction(args, ctx = {}, opts = {}) {
  const { action } = args;
  const shot = () => (opts.quiet ? {} : { screenshot: takeScreenshot().base64 });

  if (!PIXEL_ACTIONS.has(action)) {
    return `Error: unknown computer action '${action}'. Available: ${ACTION_LIST}`;
  }
  if (!isAvailable() && action !== 'screenshot' && action !== 'screen_size') {
    if (IS_WIN) return 'Error: Desktop automation unavailable (System.Windows.Forms not found)';
    if (IS_LINUX) return 'Error: xdotool and scrot required. Run: sudo apt install xdotool scrot';
    return 'Error: desktop control needs the Xcode command line tools (xcode-select --install) or cliclick (brew install cliclick)';
  }
  if (IS_LINUX && !linux.isAvailable() && action !== 'screenshot' && action !== 'screen_size') {
    return 'Error: pointer and keyboard actions need xdotool and scrot (sudo apt install xdotool scrot). Element actions (see, click with element, type with element, menu) work without them.';
  }

  switch (action) {
    case 'screenshot': {
      const { base64, width, height } = takeScreenshot();
      const label = _targetApp ? `${_targetApp} window` : 'Desktop';
      return JSON.stringify({
        action: 'screenshot',
        screenshot: base64,
        screen: { width, height },
        message: `${label} screenshot (${width}x${height})`,
      });
    }

    case 'click':
    case 'double_click':
    case 'right_click': {
      const { x, y } = args;
      if (x === undefined || y === undefined) return 'Error: x and y coordinates required (or pass element)';
      const verb = action === 'click' ? 'Clicked' : action === 'double_click' ? 'Double-clicked' : 'Right-clicked';
      const loopCheck = checkClickLoop(x, y);
      recordClick(x, y);
      if (loopCheck && loopCheck.level === 'block') {
        return JSON.stringify({
          action, x: parseInt(x), y: parseInt(y),
          ...shot(), blocked: true, message: loopCheck.message,
        });
      }
      const abs = toScreen(x, y);
      const refusal = await guardPoint(abs.x, abs.y, ctx, action.replace('_', '-'));
      if (refusal) return `Error: ${refusal}`;
      await focusTarget();
      if (DRY_INPUT) {
        _dryLog.push(['mouse', action, abs.x, abs.y]);
      } else if (IS_WIN) {
        win32.mouseAction(action, abs.x, abs.y);
      } else if (IS_LINUX) {
        linux.mouseAction(action, abs.x, abs.y);
      } else {
        await rawMouse(action, abs.x, abs.y);
      }
      _snapDirty = true;
      _lastRecordable = { ...args };
      if (!opts.quiet) await sleep(300);
      const msg = loopCheck
        ? `${verb} at (${x}, ${y}). ${loopCheck.message}`
        : `${verb} at (${x}, ${y})`;
      return JSON.stringify({
        action, x: parseInt(x), y: parseInt(y),
        ...shot(), message: msg,
      });
    }

    case 'type': {
      const { text } = args;
      if (!text) return 'Error: text required';
      const refusal = await guardKeyboard(ctx, 'type text');
      if (refusal) return `Error: ${refusal}`;
      resetClickHistory();
      await focusTarget();
      await sleep(150);
      await rawType(String(text));
      if (args.submit !== undefined && truthy(args.submit)) {
        await sleep(100);
        await rawKey('return');
      }
      _snapDirty = true;
      _lastRecordable = { ...args };
      if (!opts.quiet) await sleep(200);
      return JSON.stringify({
        action: 'type',
        text: String(text).slice(0, 50),
        ...shot(),
        message: `Typed "${String(text).slice(0, 50).replace(/\\n/g, '\u21b5').replace(/\n/g, '\u21b5')}"`,
      });
    }

    case 'key': {
      const { key } = args;
      if (!key) return 'Error: key required (e.g. return, tab, escape, space, delete, arrow-up, ctrl+c, cmd+v)';
      const refusal = await guardKeyboard(ctx, `press ${key}`);
      if (refusal) return `Error: ${refusal}`;
      resetClickHistory();
      await focusTarget();
      await rawKey(String(key));
      _snapDirty = true;
      _lastRecordable = { ...args };
      if (!opts.quiet) await sleep(300);
      return JSON.stringify({
        action: 'key', key,
        ...shot(),
        message: `Pressed ${key}`,
      });
    }

    case 'scroll': {
      resetClickHistory();
      await focusTarget();
      const { x, y, direction, amount } = args;
      const clicks = parseInt(amount) || 3;
      const region = regionFromSnap();
      const middle = region
        ? { x: region.x + Math.round(region.width / 2), y: region.y + Math.round(region.height / 2) }
        : null;

      if (IS_WIN) {
        const abs = (x !== undefined && y !== undefined) ? toScreen(x, y) : (middle || { x: 960, y: 540 });
        win32.mouseScroll(abs.x, abs.y, direction || 'down', clicks);
      } else if (IS_LINUX) {
        const abs = (x !== undefined && y !== undefined) ? toScreen(x, y) : (middle || { x: 960, y: 540 });
        linux.mouseScroll(abs.x, abs.y, direction || 'down', clicks);
      } else {
        const abs = (x !== undefined && y !== undefined) ? toScreen(x, y) : middle;
        let scrolled = false;
        if (ui.isAvailable()) {
          // Real scroll-wheel events through the helper.
          const req = { cmd: 'mouse', op: 'scroll', direction: direction === 'up' ? 'up' : 'down', lines: clicks * 3 };
          if (abs) { req.x = abs.x; req.y = abs.y; }
          const res = await ui.call(req, { timeout: 8000 });
          scrolled = !!res.ok;
        }
        if (!scrolled && cliclickPath) {
          if (abs) run(`${cliclickPath} m:${abs.x},${abs.y}`);
          const keyDir = direction === 'up' ? 'arrow-up' : 'arrow-down';
          for (let i = 0; i < Math.abs(clicks); i++) {
            run(`${cliclickPath} kp:${keyDir}`);
          }
        }
      }
      _snapDirty = true;
      _lastRecordable = { ...args };
      if (!opts.quiet) await sleep(300);
      return JSON.stringify({
        action: 'scroll',
        direction: direction || 'down',
        amount: clicks,
        ...shot(),
        message: `Scrolled ${direction || 'down'} ${clicks} units`,
      });
    }

    case 'move': {
      const { x, y } = args;
      if (x === undefined || y === undefined) return 'Error: x and y coordinates required';
      const abs = toScreen(x, y);
      if (IS_WIN) {
        win32.mouseAction('move', abs.x, abs.y);
      } else if (IS_LINUX) {
        linux.mouseAction('move', abs.x, abs.y);
      } else {
        await rawMouse('move', abs.x, abs.y);
      }
      return JSON.stringify({
        action: 'move', x: parseInt(x), y: parseInt(y),
        ...shot(),
        message: `Moved cursor to (${x}, ${y})`,
      });
    }

    case 'drag': {
      const { from_x, from_y, to_x, to_y } = args;
      if (from_x === undefined || from_y === undefined || to_x === undefined || to_y === undefined) {
        return 'Error: from_x, from_y, to_x, and to_y required';
      }
      const absFrom = toScreen(from_x, from_y);
      const absTo = toScreen(to_x, to_y);
      const refusal = await guardPoint(absFrom.x, absFrom.y, ctx, 'drag');
      if (refusal) return `Error: ${refusal}`;
      await focusTarget();
      if (IS_WIN) {
        win32.mouseDrag(absFrom.x, absFrom.y, absTo.x, absTo.y);
      } else if (IS_LINUX) {
        linux.mouseDrag(absFrom.x, absFrom.y, absTo.x, absTo.y);
      } else if (cliclickPath) {
        run(`${cliclickPath} dd:${absFrom.x},${absFrom.y} du:${absTo.x},${absTo.y}`);
      } else {
        await helperInput({ cmd: 'mouse', op: 'drag', x: absFrom.x, y: absFrom.y, toX: absTo.x, toY: absTo.y });
      }
      _snapDirty = true;
      _lastRecordable = { ...args };
      if (!opts.quiet) await sleep(300);
      return JSON.stringify({
        action: 'drag',
        from: { x: parseInt(from_x), y: parseInt(from_y) },
        to: { x: parseInt(to_x), y: parseInt(to_y) },
        ...shot(),
        message: `Dragged from (${from_x}, ${from_y}) to (${to_x}, ${to_y})`,
      });
    }

    case 'screen_size': {
      const size = getScreenSize();
      return JSON.stringify({
        action: 'screen_size', ...size,
        message: `Screen size: ${size.width}x${size.height}`,
      });
    }

    case 'cursor_position': {
      let pos;
      if (IS_WIN) {
        pos = win32.getCursorPosition();
      } else if (IS_LINUX) {
        pos = linux.getCursorPosition();
      } else {
        const at = await readCursor();
        pos = at ? `${at.x},${at.y}` : 'unknown';
      }
      return JSON.stringify({
        action: 'cursor_position', position: pos,
        message: `Cursor at ${pos}`,
      });
    }

    default:
      return `Error: unknown computer action '${action}'. Available: ${ACTION_LIST}`;
  }
}

/** A pixel action inside a batch: no screenshot, one-line result. */
async function pixelStep(step, ctx) {
  let out;
  try {
    out = await pixelAction(step, ctx, { quiet: true });
  } catch (err) {
    return { error: (err.stderr || err.message || 'failed').toString().trim().split('\n')[0] };
  }
  if (typeof out === 'string' && out.startsWith('Error: ')) return { error: out.slice(7) };
  try {
    const parsed = JSON.parse(out);
    if (parsed.blocked) return { error: parsed.message };
    return { summary: parsed.message || step.action };
  } catch {
    return { summary: String(out).slice(0, 200) };
  }
}

// ── Dispatcher ─────────────────────────────────────────────────────────────

const PIXEL_ACTIONS = new Set(['screenshot', 'click', 'double_click', 'right_click', 'type', 'key', 'scroll', 'move', 'drag', 'screen_size', 'cursor_position']);
const ACTION_LIST = 'see, open, apps, click, double_click, right_click, type, menu, select, set, read, wait, run, screenshot, key, scroll, move, drag, screen_size, cursor_position';

const ACTION_ALIASES = {
  look: 'see', inspect: 'see', elements: 'see', outline: 'see', observe: 'see', describe: 'see', snapshot: 'see', ui: 'see',
  launch: 'open', activate: 'open', switch: 'open', open_app: 'open', focus_app: 'open',
  list_apps: 'apps', windows: 'apps',
  press: 'click', tap: 'click', left_click: 'click', doubleclick: 'double_click', rightclick: 'right_click',
  fill: 'type', input: 'type', enter_text: 'type', write: 'type',
  choose: 'select', pick: 'select',
  toggle: 'set', set_value: 'set',
  menu_select: 'menu', menu_click: 'menu',
  read_text: 'read', get_text: 'read',
  sleep: 'wait', wait_for: 'wait',
  batch: 'run', sequence: 'run', steps: 'run',
  keypress: 'key', hotkey: 'key',
};

function normalizeArgs(input) {
  const args = { ...(input && typeof input === 'object' ? input : {}) };
  if (typeof args.action === 'string') {
    let action = args.action.trim().toLowerCase().replace(/[\s-]+/g, '_');
    if (action === 'check') { action = 'set'; if (args.value === undefined) args.value = true; }
    else if (action === 'uncheck') { action = 'set'; if (args.value === undefined) args.value = false; }
    else if (action === 'press' && !hasElement(args) && args.key !== undefined) action = 'key';
    else action = ACTION_ALIASES[action] || action;
    args.action = action;
  }
  // Common slips: the element passed under another name.
  if (!hasElement(args)) {
    for (const alt of ['ref', 'target_element', 'label', 'id']) {
      if (args[alt] !== undefined && args[alt] !== null && args[alt] !== '' && args.action !== 'open') { args.element = args[alt]; break; }
    }
  }
  return args;
}

/**
 * Attach what the window looks like now. Goes to the user's Live View as
 * `preview`; goes to the model too (as `screenshot`) only when asked for or
 * when the element list was too thin to work from.
 */
function attachView(out, r, args, ctx) {
  if (ctx.preview === false || r.noView || process.env.PRE_COMPUTER_PREVIEW === '0') return;
  const forModel = r.needsEyes || (args.screenshot !== undefined && truthy(args.screenshot));
  try {
    const region = regionFromSnap();
    const shot = takeScreenshot(region ? { region } : {});
    if (!shot.base64) return;
    out[forModel ? 'screenshot' : 'preview'] = shot.base64;
    out.screen = { width: shot.width, height: shot.height };
    if (r.frame && r.frame.length >= 4 && _snap && _snap.frames !== false) {
      const rect = [
        Math.round((r.frame[0] - _windowOffset.x) / _coordScale),
        Math.round((r.frame[1] - _windowOffset.y) / _coordScale),
        Math.round(r.frame[2] / _coordScale),
        Math.round(r.frame[3] / _coordScale),
      ];
      // Only when it lies inside this image (the window may have changed since).
      const inside = rect[0] >= -2 && rect[1] >= -2 && rect[0] + rect[2] <= shot.width + 2 && rect[1] + rect[3] <= shot.height + 2;
      if (rect[2] > 0 && rect[3] > 0 && inside) out.highlight = rect;
    }
  } catch {}
}

/**
 * Main computer use dispatcher.
 * ctx.confirm(detail) → Promise<boolean>   ask the user before a risky step
 * ctx.signal                               AbortSignal for the Stop button
 * ctx.preview === false                    skip the Live View capture
 */
async function computerUse(input, ctx = {}) {
  const args = normalizeArgs(input);
  const { action } = args;
  if (!action) return `Error: action required (${ACTION_LIST.replace(/, /g, '|')})`;
  _lastRecordable = null;

  const passive = action === 'screen_size' || action === 'cursor_position';
  if (!passive && await failsafeTripped()) return FAILSAFE_MESSAGE;

  try {
    if (action === 'run' || isElementAction(args)) {
      if (!ui.isAvailable() && action !== 'run' && action !== 'wait') {
        // No accessibility helper here: fall back to eyes where that makes sense.
        if (action === 'open') {
          const name = String(args.app || args.target || args.name || args.text || '').trim();
          if (!name) return 'Error: app required';
          setTargetApp(name);
          if (!platform.openTarget(name)) return `Error: could not open "${name}"`;
          await sleep(1500);
          return pixelAction({ action: 'screenshot' }, ctx);
        }
        if (action === 'see') {
          if (args.app) setTargetApp(String(args.app));
          return pixelAction({ action: 'screenshot' }, ctx);
        }
        return `Error: element control is unavailable on this machine (${ui.unavailableReason()}). Use action=screenshot, then click and type by x,y coordinates.`;
      }
      const r = action === 'run' ? await runBatch(args, ctx) : await elementAction(args, ctx);
      if (r.error) return `Error: ${r.error}`;
      const out = { action, text: r.text };
      const app = (_snap && _snap.app && _snap.app.name) || _targetApp;
      if (app) out.app = app;
      if (r.summary) out.message = String(r.summary).split('\n')[0];
      if (r.failed) out.failed = true;
      attachView(out, r, args, ctx);
      if (r.needsEyes) {
        out.text += out.screenshot
          ? '\nThis window exposes few elements — a screenshot is attached; click by x,y for anything not listed.'
          : '\nThis window exposes few elements — use action=screenshot and click by x,y for anything not listed.';
      }
      return JSON.stringify(out);
    }
    return await pixelAction(args, ctx);
  } catch (err) {
    const msg = (err.stderr || err.message || '').toString().trim().split('\n')[0];
    return `Error: ${msg}`;
  }
}

/** The last call in a replayable form (labels instead of element numbers). */
function recordableArgs(args) {
  return _lastRecordable || { ...(args || {}) };
}

/** Compile the macOS helper ahead of first use. */
function warmup() {
  return ui.warmup();
}

module.exports = {
  computerUse, isAvailable, setTargetApp, maximizeTargetWindow, restoreFocus,
  elementControlAvailable, resetSafety, recordableArgs, warmup,
  _dryLog,
};
