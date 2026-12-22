// PRE Buddy daemon manager — spawn / stop the unified robot daemon.
//
// The robot needs one host process holding its BLE link (voice + ambient +
// presence + control). That process lives in the pre-buddy repo
// (tools/buddy_daemon.py); this module lets PRE's GUI Start/Stop button launch
// and kill it, so the user never types a python command.
//
// Paths default to ~/pre-buddy with its .venv, overridable via env:
//   PRE_BUDDY_DIR     — repo root (default: ~/pre-buddy)
//   PRE_BUDDY_PYTHON  — python interpreter (default: <dir>/.venv/bin/python)

const { spawn } = require('child_process');
const path = require('path');
const os = require('os');
const fs = require('fs');

const DIR = process.env.PRE_BUDDY_DIR || path.join(os.homedir(), 'pre-buddy');
const PYTHON = process.env.PRE_BUDDY_PYTHON || path.join(DIR, '.venv', 'bin', 'python');
const SCRIPT = path.join(DIR, 'tools', 'buddy_daemon.py');
const LOG = path.join(os.homedir(), '.pre', 'buddy-daemon.log');

let child = null;
let onStateChange = () => {};

function isInstalled() {
  return fs.existsSync(SCRIPT) && fs.existsSync(PYTHON);
}

function isRunning() {
  return !!(child && child.exitCode === null && !child.killed);
}

function setOnStateChange(fn) { onStateChange = typeof fn === 'function' ? fn : () => {}; }

// Launch the daemon. Returns { ok, message }. No-op (ok:true) if already running.
function start() {
  if (isRunning()) return { ok: true, message: 'already running' };
  if (!isInstalled()) {
    return { ok: false, message: `PRE Buddy not found at ${DIR} (set PRE_BUDDY_DIR / PRE_BUDDY_PYTHON)` };
  }
  let logFd;
  try {
    fs.mkdirSync(path.dirname(LOG), { recursive: true });
    logFd = fs.openSync(LOG, 'a');
  } catch { logFd = 'ignore'; }
  try {
    child = spawn(PYTHON, [SCRIPT], {
      cwd: DIR,
      stdio: ['ignore', logFd, logFd],
      env: { ...process.env },
    });
  } catch (err) {
    child = null;
    return { ok: false, message: `spawn failed: ${err.message}` };
  }
  child.on('exit', (code, signal) => {
    console.log(`[buddy-daemon] exited (code=${code} signal=${signal})`);
    child = null;
    onStateChange();
  });
  child.on('error', (err) => {
    console.error(`[buddy-daemon] error: ${err.message}`);
    child = null;
    onStateChange();
  });
  console.log(`[buddy-daemon] started (pid=${child.pid}); log → ${LOG}`);
  onStateChange();
  return { ok: true, message: 'started' };
}

// Stop the daemon (SIGINT → graceful asyncio shutdown; SIGKILL fallback).
function stop() {
  if (!isRunning()) return { ok: true, message: 'not running' };
  const c = child;
  try { c.kill('SIGINT'); } catch {}
  setTimeout(() => { try { if (c.exitCode === null) c.kill('SIGKILL'); } catch {} }, 4000);
  return { ok: true, message: 'stopping' };
}

function status() {
  return { running: isRunning(), installed: isInstalled(), dir: DIR };
}

// Best-effort shutdown when PRE itself exits.
function shutdown() { if (isRunning()) { try { child.kill('SIGINT'); } catch {} } }

module.exports = { start, stop, status, isRunning, isInstalled, setOnStateChange, shutdown };
