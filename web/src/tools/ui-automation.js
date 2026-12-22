// PRE Web GUI — element-level desktop control
//
// Reads an application's user interface through the operating system's
// accessibility tree and acts on named elements (buttons, fields, menus)
// instead of guessing pixel coordinates from a screenshot.
//
//   macOS    native/pre-ax.swift   Accessibility API (compiled on first use)
//   Windows  native/pre-uia.ps1    UI Automation via PowerShell
//   Linux    native/pre-atspi.py   AT-SPI2 via PyGObject
//
// All three helpers speak one protocol: a JSON request in, a JSON response
// out, `ok` on every response and `code` + `error` on failures. This module
// runs them and holds the platform-independent logic: stable element numbers,
// the text outline shown to the model, change summaries, label lookup and the
// risk check behind confirmations.

'use strict';

const { spawn, execFileSync } = require('child_process');
const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { IS_WIN, IS_MAC, IS_LINUX } = require('../platform');

const NATIVE_DIR = path.join(__dirname, 'native');
const PRE_DIR = path.join(os.homedir(), '.pre');
const BIN_DIR = path.join(PRE_DIR, 'bin');
const POLICY_FILE = path.join(PRE_DIR, 'computer.json');

// ── Backend ────────────────────────────────────────────────────────────────

let _backend; // undefined: not looked for yet · null: none · object: usable
let _compile = null;

function quietExec(cmd, args, timeout = 6000) {
  try {
    execFileSync(cmd, args, { timeout, stdio: 'ignore', windowsHide: true });
    return true;
  } catch {
    return false;
  }
}

function findBackend() {
  if (process.env.PRE_UI_AUTOMATION === '0') return null;
  try {
    if (IS_MAC) {
      const src = path.join(NATIVE_DIR, 'pre-ax.swift');
      if (!fs.existsSync(src)) return null;
      const hash = crypto.createHash('sha1').update(fs.readFileSync(src)).digest('hex').slice(0, 12);
      const bin = path.join(BIN_DIR, `pre-ax-${hash}`);
      if (fs.existsSync(bin)) return { kind: 'ax', bin, src, ready: true };
      // Needs the Swift compiler from the Xcode command line tools.
      if (quietExec('xcode-select', ['-p'])) return { kind: 'ax', bin, src, ready: false };
      return null;
    }
    if (IS_WIN) {
      const script = path.join(NATIVE_DIR, 'pre-uia.ps1');
      return fs.existsSync(script) ? { kind: 'uia', script } : null;
    }
    if (IS_LINUX) {
      const script = path.join(NATIVE_DIR, 'pre-atspi.py');
      if (!fs.existsSync(script)) return null;
      const ok = quietExec('python3', ['-c', "import gi; gi.require_version('Atspi', '2.0'); from gi.repository import Atspi"]);
      return ok ? { kind: 'atspi', script } : null;
    }
  } catch {}
  return null;
}

function backend() {
  if (_backend === undefined) _backend = findBackend();
  return _backend;
}

/** True when this machine can read and act on interface elements. */
function isAvailable() {
  return !!backend();
}

/** Why element control is missing, in words fit for a tool result. */
function unavailableReason() {
  if (process.env.PRE_UI_AUTOMATION === '0') return 'it is switched off (PRE_UI_AUTOMATION=0)';
  if (IS_MAC) return 'the Xcode command line tools are missing (run: xcode-select --install)';
  if (IS_LINUX) return 'the AT-SPI bindings are missing (install: python3-gi gir1.2-atspi-2.0 at-spi2-core)';
  return 'the helper script is missing';
}

function compileHelper(b) {
  if (b.ready) return Promise.resolve(true);
  if (_compile) return _compile;
  _compile = new Promise((resolve) => {
    try { fs.mkdirSync(BIN_DIR, { recursive: true }); } catch {}
    const tmp = `${b.bin}.${process.pid}.tmp`;
    const proc = spawn('swiftc', ['-O', '-o', tmp, b.src], { stdio: ['ignore', 'ignore', 'pipe'] });
    let stderr = '';
    const timer = setTimeout(() => { try { proc.kill(); } catch {} }, 240000);
    proc.stderr.on('data', (d) => { stderr += d; });
    proc.on('error', (err) => { clearTimeout(timer); b.error = err.message; _compile = null; resolve(false); });
    proc.on('close', (code) => {
      clearTimeout(timer);
      if (code !== 0) {
        b.error = stderr.split('\n').find((l) => /error:/.test(l)) || `swiftc exited with ${code}`;
        try { fs.unlinkSync(tmp); } catch {}
        _compile = null;
        return resolve(false);
      }
      try {
        fs.renameSync(tmp, b.bin);
        // Drop builds of older helper sources.
        for (const f of fs.readdirSync(BIN_DIR)) {
          if (/^pre-ax-[0-9a-f]{12}$/.test(f) && path.join(BIN_DIR, f) !== b.bin) {
            try { fs.unlinkSync(path.join(BIN_DIR, f)); } catch {}
          }
        }
        b.ready = true;
        resolve(true);
      } catch (err) {
        b.error = err.message;
        _compile = null;
        resolve(false);
      }
    });
  });
  return _compile;
}

/** Build the macOS helper ahead of first use. Safe to call anywhere. */
function warmup() {
  const b = backend();
  if (b && b.kind === 'ax' && !b.ready) return compileHelper(b);
  return Promise.resolve(!!b);
}

function runProcess(cmd, args, input, timeout) {
  return new Promise((resolve) => {
    let proc;
    try {
      proc = spawn(cmd, args, { stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true });
    } catch (err) {
      return resolve({ stdout: '', stderr: err.message, failed: true });
    }
    let stdout = '';
    let stderr = '';
    let done = false;
    const finish = (extra) => { if (!done) { done = true; clearTimeout(timer); resolve({ stdout, stderr, ...extra }); } };
    const timer = setTimeout(() => { try { proc.kill('SIGKILL'); } catch {} finish({ timedOut: true }); }, timeout);
    proc.stdout.setEncoding('utf-8');
    proc.stderr.setEncoding('utf-8');
    proc.stdout.on('data', (d) => { if (stdout.length < 16 * 1024 * 1024) stdout += d; });
    proc.stderr.on('data', (d) => { if (stderr.length < 64 * 1024) stderr += d; });
    proc.on('error', (err) => { stderr += err.message; finish({ failed: true }); });
    proc.on('close', () => finish({}));
    proc.stdin.on('error', () => {});
    proc.stdin.end(input || '');
  });
}

let _trustPrompted = false;

/**
 * Send one request to the platform helper.
 * Never throws: failures come back as { ok: false, code, error }.
 */
async function call(req, opts = {}) {
  const b = backend();
  if (!b) return { ok: false, code: 'unavailable', error: `Element control is unavailable: ${unavailableReason()}.` };
  const timeout = opts.timeout || 15000;
  const json = JSON.stringify(req);
  let res;

  if (b.kind === 'custom') {
    try { return await b.run(req); } catch (err) { return { ok: false, code: 'error', error: err.message }; }
  } else if (b.kind === 'ax') {
    if (!(await compileHelper(b))) {
      return { ok: false, code: 'unavailable', error: `Element control is unavailable: the helper failed to build (${b.error || 'unknown error'}).` };
    }
    res = await runProcess(b.bin, [], json, timeout);
  } else if (b.kind === 'uia') {
    res = await runProcess('powershell.exe', [
      '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
      '-File', b.script, Buffer.from(json, 'utf-8').toString('base64'),
    ], '', Math.max(timeout, 25000));
  } else {
    res = await runProcess('python3', [b.script], json, timeout);
  }

  if (res.timedOut) return { ok: false, code: 'timeout', error: 'The application did not answer in time.' };
  const text = (res.stdout || '').trim();
  const start = text.indexOf('{');
  if (start === -1) {
    const why = (res.stderr || '').trim().split('\n').filter(Boolean).pop() || 'no output from the helper';
    return { ok: false, code: 'error', error: why.slice(0, 300) };
  }
  let parsed;
  try {
    parsed = JSON.parse(text.slice(start));
  } catch {
    return { ok: false, code: 'error', error: 'The helper returned unreadable output.' };
  }
  if (parsed && parsed.code === 'not_trusted' && IS_MAC && !_trustPrompted && b.kind === 'ax') {
    // Ask macOS to show its permission dialog once per run.
    _trustPrompted = true;
    runProcess(b.bin, [], JSON.stringify({ cmd: 'probe', prompt: true }), 8000);
  }
  return parsed;
}

/** Tests can substitute the helper: _setBackend({ kind: 'custom', run }). */
function _setBackend(b) {
  _backend = b;
  _compile = null;
}

// ── Element numbering ──────────────────────────────────────────────────────

const INTERACTIVE = new Set([
  'button', 'link', 'field', 'secure', 'checkbox', 'radio', 'switch', 'tab',
  'combo', 'menu', 'menuitem', 'slider', 'stepper', 'disclosure', 'row',
]);

/**
 * Gives every element a number that stays the same from one look to the
 * next, so "[12]" keeps meaning the same control while the window is open.
 */
class RefTable {
  constructor() {
    this.reset();
  }

  reset() {
    this.scope = null;
    this.byKey = new Map();
    this.next = 1;
  }

  /** Number the elements of a snapshot in place. Returns true if numbering restarted. */
  assign(snapshot) {
    const scope = `${(snapshot.app && (snapshot.app.pid || snapshot.app.name)) || ''}`;
    let restarted = false;
    if (scope !== this.scope || this.next > 900) {
      this.reset();
      this.scope = scope;
      restarted = true;
    }
    // A labelled control is known by its role and label (and which one it is,
    // when several share a label), so it keeps its number when the layout
    // around it shifts. Captions and unlabelled elements are known by position.
    const seen = new Map();
    for (const el of snapshot.elements || []) {
      let key;
      if (el.k !== 'text' && el.n) {
        const base = `${el.r || ''}\u0001${el.n}`;
        const nth = seen.get(base) || 0;
        seen.set(base, nth + 1);
        key = `n\u0001${base}\u0001${nth}`;
      } else {
        key = `p\u0001${el.p}\u0001${el.r || ''}`;
      }
      let num = this.byKey.get(key);
      if (!num) {
        num = this.next++;
        this.byKey.set(key, num);
      }
      el.num = num;
    }
    return restarted;
  }
}

// ── Text helpers ───────────────────────────────────────────────────────────

function trunc(text, max) {
  const s = String(text == null ? '' : text).replace(/\s+/g, ' ').trim();
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}

function norm(text) {
  return String(text == null ? '' : text)
    .toLowerCase()
    .replace(/\u2026/g, '...')
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/\s+/g, ' ')
    .replace(/[\s:.]+$/, '')
    .trim();
}

/** `button "Save"` — how one element is named in results. */
function describe(el) {
  if (!el) return 'element';
  const name = el.n ? ` "${trunc(el.n, 60)}"` : '';
  return `${el.k || 'element'}${name}`;
}

function stateOf(el) {
  const bits = [];
  if (el.c === true) bits.push('checked');
  else if (el.c === false && (el.k === 'checkbox' || el.k === 'switch' || el.k === 'radio')) bits.push('unchecked');
  else if (el.c === 'mixed') bits.push('mixed');
  if (el.s) bits.push('selected');
  if (el.x === true) bits.push('expanded');
  else if (el.x === false) bits.push('collapsed');
  if (el.fo) bits.push('focused');
  if (el.e === false) bits.push('disabled');
  return bits;
}

function lineOf(el) {
  let line = `[${el.num}] ${el.k}`;
  if (el.n) line += ` "${trunc(el.n, 90)}"`;
  if (el.k === 'secure') line += ' = (hidden)';
  else if (el.v !== undefined && el.v !== null && el.v !== '' && norm(el.v) !== norm(el.n)) line += ` = "${trunc(el.v, 90)}"`;
  const bits = stateOf(el);
  if (bits.length) line += ` (${bits.join(', ')})`;
  return line;
}

function headerOf(snapshot) {
  const app = (snapshot.app && snapshot.app.name) || 'App';
  const lines = [];
  if (snapshot.root === 'menu') {
    lines.push(`${app} — an open menu`);
  } else if (snapshot.window) {
    const title = snapshot.window.title ? `"${trunc(snapshot.window.title, 70)}"` : '(untitled)';
    lines.push(`${app} — window ${title}`);
  } else {
    lines.push(`${app} — no window is open`);
  }
  const others = (snapshot.windows || []).filter((t, i) => t && i !== ((snapshot.window && snapshot.window.index) || 0));
  if (others.length) lines.push(`Other windows: ${others.slice(0, 6).map((t) => `"${trunc(t, 40)}"`).join(', ')}`);
  if (snapshot.menus && snapshot.menus.length) lines.push(`Menu bar: ${snapshot.menus.slice(0, 14).join(', ')}`);
  return lines;
}

/**
 * The text view of a window given to the model.
 * opts.filter keeps only elements whose kind or label matches.
 */
function formatOutline(snapshot, opts = {}) {
  const lines = headerOf(snapshot);
  let elements = snapshot.elements || [];
  const filter = norm(opts.filter);
  if (filter) {
    elements = elements.filter((el) => el.k === filter || norm(el.n).includes(filter) || norm(el.v).includes(filter));
  }
  const limit = opts.limit || 260;
  const shown = elements.slice(0, limit);

  // Indent by listed ancestors so rows, menus and groups read as groups.
  const stack = [];
  for (const el of shown) {
    while (stack.length && !(el.p.startsWith(`${stack[stack.length - 1]}.`))) stack.pop();
    lines.push(`${'  '.repeat(Math.min(stack.length, 3))}${lineOf(el)}`);
    stack.push(el.p);
  }

  if (!shown.length) {
    if (filter) lines.push(`No element matches "${opts.filter}".`);
    else if (snapshot.root !== 'none') lines.push('No accessible elements found in this window.');
  }
  if (elements.length > shown.length) lines.push(`… ${elements.length - shown.length} more not shown — narrow with filter.`);
  else if (snapshot.truncated) lines.push('… the window has more elements than listed — narrow with filter, or scroll.');
  return lines.join('\n');
}

function signature(el) {
  return [el.n || '', el.v == null ? '' : el.v, el.e === false ? 0 : 1, el.c == null ? '' : el.c, el.s ? 1 : 0, el.x == null ? '' : el.x, el.fo ? 1 : 0].join('|');
}

/**
 * What changed between two looks at the same app.
 * Returns { sameWindow, added, removed, changed, total }.
 */
function diffSnapshots(before, after) {
  const sameWindow = !!before && !!after
    && before.root === after.root
    && ((before.window && before.window.title) || '') === ((after.window && after.window.title) || '')
    && ((before.app && before.app.pid) || 0) === ((after.app && after.app.pid) || 0);
  const prev = new Map(((before && before.elements) || []).map((el) => [el.num, el]));
  const next = new Map(((after && after.elements) || []).map((el) => [el.num, el]));
  const added = [];
  const removed = [];
  const changed = [];
  for (const [num, el] of next) {
    const old = prev.get(num);
    if (!old) added.push(el);
    else if (signature(old) !== signature(el)) changed.push(el);
  }
  for (const [num, el] of prev) if (!next.has(num)) removed.push(el);
  return { sameWindow, added, removed, changed, total: added.length + removed.length + changed.length };
}

/** A short "what changed" block, or the full outline when the window is new. */
function formatChanges(before, after, opts = {}) {
  const diff = diffSnapshots(before, after);
  if (!before || !diff.sameWindow || diff.total > (opts.maxLines || 36)) {
    const why = !before ? '' : !diff.sameWindow ? 'The view changed.\n' : 'Much of the window changed.\n';
    return `${why}${formatOutline(after, opts)}`;
  }
  if (!diff.total) return 'No change in the window\'s elements.';
  const lines = ['Changes:'];
  for (const el of diff.changed) lines.push(`~ ${lineOf(el)}`);
  for (const el of diff.added) lines.push(`+ ${lineOf(el)}`);
  for (const el of diff.removed) lines.push(`- [${el.num}] ${describe(el)}`);
  return lines.join('\n');
}

// ── Finding elements ───────────────────────────────────────────────────────

const KINDS = new Set([
  'button', 'link', 'field', 'secure', 'checkbox', 'radio', 'switch', 'tab', 'combo', 'menu',
  'menuitem', 'slider', 'stepper', 'disclosure', 'row', 'text', 'heading', 'image',
]);

/**
 * Resolve what the model passed as `element` against a numbered snapshot.
 * Accepts an element number ("[12]", or a bare 12), a label ("Save"), or
 * kind:label ("button:Save"). Returns { el } or { error }.
 * opts.labelOnly — never read the value as an element number.
 */
function findElement(snapshot, ref, opts = {}) {
  const elements = (snapshot && snapshot.elements) || [];
  if (ref === undefined || ref === null || ref === '') return { error: 'No element given.' };

  const asText = String(ref).trim();

  // "[15] 2" or '[15] button "2"' — a number with its label, as the outline
  // prints it. The label is what the caller means; the number is easy to
  // miscopy. When the two disagree, say so instead of pressing the wrong thing.
  const numbered = !opts.labelOnly && asText.match(/^\[#?(\d+)\]\s+(\S[\s\S]*)$/);
  if (numbered) {
    const num = parseInt(numbered[1], 10);
    const byNumber = elements.find((e) => e.num === num);
    let said = numbered[2].trim();
    const kindWord = said.match(/^([a-z]+)\s*:?\s+(.+)$/i);
    if (kindWord && KINDS.has(kindWord[1].toLowerCase())) said = kindWord[2].trim();
    said = said.replace(/^["'“”]+|["'“”]+$/g, '').replace(/\s*=\s*["“][\s\S]*$/, '').trim();
    const want = norm(said);
    const agrees = (e) => {
      const have = norm(e.n) || norm(e.v);
      return !!want && !!have && (have === want || have.includes(want) || want.includes(have));
    };
    if (byNumber && (!want || agrees(byNumber))) return { el: byNumber };
    const byLabel = want ? elements.filter((e) => norm(e.n) === want) : [];
    if (byLabel.length) {
      return {
        error: `Element [${num}] is ${byNumber ? describe(byNumber) : 'not on screen'}, not "${said}". `
          + `The element labelled "${said}" is ${byLabel.map((e) => `[${e.num}]`).slice(0, 4).join(' or ')}.`,
      };
    }
    if (byNumber) return { el: byNumber }; // the words were only a loose description
    return { error: `Element [${num}] is not on screen any more. Use action=see for the current elements.` };
  }

  const bracketed = asText.match(/^\[#?(\d+)\]$/) || asText.match(/^#(\d+)$/);
  const bare = asText.match(/^\d+$/);
  if (!opts.labelOnly && (bracketed || bare)) {
    const num = parseInt(bracketed ? bracketed[1] : asText, 10);
    const byNumber = elements.find((e) => e.num === num);
    if (bracketed) {
      if (byNumber) return { el: byNumber };
      return { error: `Element [${num}] is not on screen any more. Use action=see for the current elements.` };
    }
    // A bare number can also be a label: the "7" key, the 12th of the month.
    const byLabel = elements.filter((e) => norm(e.n) === asText);
    if (byNumber && byLabel.length && !byLabel.includes(byNumber)) {
      return {
        error: `"${asText}" is ambiguous: element [${num}] is ${describe(byNumber)}, and ${lineOf(byLabel[0])} is labelled "${asText}". `
          + `Pass "[${num}]" for the numbered element, or "[${byLabel[0].num}]" for the one labelled "${asText}".`,
      };
    }
    if (byNumber) return { el: byNumber };
    if (!byLabel.length) return { error: `Element [${num}] is not on screen any more. Use action=see for the current elements.` };
  }

  let kind = null;
  let label = asText;
  const split = asText.match(/^([a-z]+)\s*:\s*(.+)$/i);
  if (split && KINDS.has(split[1].toLowerCase())) {
    kind = split[1].toLowerCase();
    label = split[2];
  }
  const want = norm(label);
  if (!want) return { error: 'No element given.' };

  const pool = kind ? elements.filter((e) => e.k === kind) : elements;
  const tiers = [
    pool.filter((e) => norm(e.n) === want),
    pool.filter((e) => norm(e.n).startsWith(want)),
    pool.filter((e) => norm(e.n).includes(want)),
    pool.filter((e) => e.k !== 'secure' && norm(e.v) === want),
  ];
  for (const tier of tiers) {
    if (!tier.length) continue;
    // Prefer something that can be acted on over a caption with the same text.
    const usable = tier.filter((e) => INTERACTIVE.has(e.k) && e.e !== false);
    const active = tier.filter((e) => INTERACTIVE.has(e.k));
    const best = usable.length ? usable : active.length ? active : tier;
    if (best.length === 1) return { el: best[0] };
    const first = best[0];
    if (best.every((e) => e.k === first.k && norm(e.n) === norm(first.n)) && best.length <= 2) return { el: first, ambiguous: best.length };
    return {
      error: `${best.length} elements match "${label}": ${best.slice(0, 8).map((e) => lineOf(e)).join('; ')}. Pass the number in brackets, e.g. "[${first.num}]".`,
    };
  }
  return { error: `No element labelled "${label}" in this window. Use action=see to list what is there.` };
}

/** The smallest numbered element whose frame contains a screen point. */
function elementAt(snapshot, x, y) {
  let best = null;
  let bestArea = Infinity;
  for (const el of (snapshot && snapshot.elements) || []) {
    const f = el.f;
    if (!f || f.length < 4) continue;
    if (x >= f[0] && y >= f[1] && x <= f[0] + f[2] && y <= f[1] + f[3]) {
      const area = f[2] * f[3];
      if (area < bestArea) { best = el; bestArea = area; }
    }
  }
  return best;
}

/** "File > Save As…" → ["File", "Save As…"] */
function parseMenuPath(value) {
  if (Array.isArray(value)) return value.map((s) => String(s).trim()).filter(Boolean);
  if (value === undefined || value === null) return [];
  return String(value).split(/\s*(?:>|→|›|»|\|)\s*/).map((s) => s.trim()).filter(Boolean);
}

// ── Policy and risk ────────────────────────────────────────────────────────

const DEFAULT_POLICY = {
  // "risky": ask before destructive or outward-facing steps · "always" · "never"
  confirm: 'risky',
  // Moving the pointer into the top-left screen corner halts desktop control.
  failsafe: true,
  // Apps where every step asks first.
  confirmApps: ['1Password', 'Bitwarden', 'KeePassXC', 'KeePass', 'LastPass', 'Dashlane', 'Keychain Access', 'Passwords', 'Credential Manager', 'Seahorse'],
  // Apps the agent may not operate at all.
  blockedApps: [],
};

let _policy = null;
let _policyStamp = -1;

function loadPolicy() {
  let stamp = 0;
  try { stamp = fs.statSync(POLICY_FILE).mtimeMs; } catch {}
  if (_policy && stamp === _policyStamp) return _policy;
  let user = {};
  if (stamp) {
    try { user = JSON.parse(fs.readFileSync(POLICY_FILE, 'utf-8')) || {}; } catch { user = {}; }
  }
  const list = (v, fallback) => (Array.isArray(v) ? v.filter((s) => typeof s === 'string' && s.trim()) : fallback);
  _policy = {
    confirm: ['risky', 'always', 'never'].includes(user.confirm) ? user.confirm : DEFAULT_POLICY.confirm,
    failsafe: user.failsafe !== false,
    confirmApps: list(user.confirmApps, DEFAULT_POLICY.confirmApps),
    blockedApps: list(user.blockedApps, DEFAULT_POLICY.blockedApps),
  };
  _policyStamp = stamp;
  return _policy;
}

// Labels that destroy data, spend money, send something out, or grant access.
const RISKY_LABEL = new RegExp(
  '(^|[^a-z])('
  + 'delete|remove|erase|wipe|discard|trash|uninstall|clear all|clear history|reset|factory'
  + '|send|submit|post|publish|reply all|tweet'
  + '|pay|buy|purchase|order now|place order|checkout|check out|subscribe|donate|transfer|withdraw'
  + '|sign out|log out|logout|shut ?down|restart|power off|deactivate|revoke|unsubscribe'
  + '|allow|authorize|authorise|grant|trust|install|unlock|agree|accept'
  + "|don'?t save|overwrite"
  + ')([^a-z]|$)', 'i'
);

function appMatches(list, appName) {
  const name = norm(appName);
  if (!name) return false;
  return list.some((entry) => {
    const e = norm(entry);
    return e && (name === e || name.includes(e));
  });
}

/**
 * Decide whether a step may run, needs the user's yes, or is refused.
 * step: { verb, label, kind, app, text }
 * Returns { level: 'allow' | 'confirm' | 'block', reason }.
 */
function classifyRisk(step, policy = loadPolicy()) {
  const app = step.app || '';
  if (appMatches(policy.blockedApps, app)) {
    return { level: 'block', reason: `${app} is on the blocked list in ~/.pre/computer.json` };
  }
  if (policy.confirm === 'never') return { level: 'allow', reason: '' };
  if (policy.confirm === 'always') return { level: 'confirm', reason: 'every desktop step asks first (confirm: "always")' };
  if (appMatches(policy.confirmApps, app)) {
    return { level: 'confirm', reason: `${app} holds passwords or secrets` };
  }
  if (step.kind === 'secure' && step.verb === 'type') {
    return { level: 'confirm', reason: 'this types into a password field' };
  }
  if (step.label && ['press', 'menu', 'select', 'click'].includes(step.verb) && RISKY_LABEL.test(step.label)) {
    return { level: 'confirm', reason: `"${trunc(step.label, 60)}" may delete, send, pay for or authorise something` };
  }
  return { level: 'allow', reason: '' };
}

module.exports = {
  // helper
  isAvailable, unavailableReason, warmup, call, _setBackend,
  // logic
  RefTable, formatOutline, formatChanges, diffSnapshots, findElement, elementAt,
  parseMenuPath, describe, lineOf, norm, trunc,
  // safety
  classifyRisk, loadPolicy, DEFAULT_POLICY, POLICY_FILE, INTERACTIVE,
};
