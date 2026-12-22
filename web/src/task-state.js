// Per-task state artifact — the harness's answer to "a mid-tier model can't hold
// a plan + six constraints across 20 tool-turns."
//
// Principle: the model owns DECISIONS (what the plan and constraints are, and
// marking progress). The harness owns STATE (persisting them and re-surfacing
// the UNFINISHED ones every turn). Once the model records a constraint, it is
// re-injected into context each turn so it can't quietly drop off — the same
// reason a pre-flight checklist doesn't forget the last item.
//
// Off unless PRE_TASK_STATE=1. Stored per-session under ~/.pre/task-state so it
// also survives a background-agent resume.

const fs = require('fs');
const path = require('path');
const { PRE_DIR } = require('./constants');

const DIR = path.join(PRE_DIR, 'task-state');

function enabled() { return process.env.PRE_TASK_STATE === '1'; }

// Live-update broadcaster (set from server.js). Both the model (task_state tool)
// and the user (plan panel REST edits) go through save()/clear(), so broadcasting
// here pushes every change to the connected client — the plan panel updates live.
let _broadcast = null;
function setBroadcast(fn) { _broadcast = fn; }
function _emit(sessionId, state) {
  if (!_broadcast) return;
  try { _broadcast({ type: 'task_state', sessionId, state }); } catch { /* best-effort */ }
}

function _file(sessionId) {
  const safe = String(sessionId || 'default').replace(/[^a-zA-Z0-9._-]/g, '_');
  return path.join(DIR, `${safe}.json`);
}

function load(sessionId) {
  try { return JSON.parse(fs.readFileSync(_file(sessionId), 'utf-8')); }
  catch { return null; }
}

function save(sessionId, state) {
  try { fs.mkdirSync(DIR, { recursive: true }); fs.writeFileSync(_file(sessionId), JSON.stringify(state, null, 2)); }
  catch { /* best-effort */ }
  _emit(sessionId, state);
  return state;
}

function clear(sessionId) {
  try { fs.unlinkSync(_file(sessionId)); } catch { /* already gone */ }
  _emit(sessionId, null);
}

// Normalize step/constraint entries (plain strings or {text,done}) → {text,done}.
function _items(list) {
  if (!Array.isArray(list)) return [];
  return list
    .map(x => typeof x === 'string'
      ? { text: x.trim(), done: false }
      : { text: String(x.text ?? x.step ?? x.constraint ?? '').trim(), done: !!x.done })
    .filter(i => i.text);
}

function setPlan(sessionId, { task, plan, constraints } = {}) {
  const state = load(sessionId) || {};
  if (task != null) state.task = String(task).trim();
  if (plan != null) state.steps = _items(plan);
  if (constraints != null) state.constraints = _items(constraints);
  return save(sessionId, state);
}

// Mark matching entries done. Selectors: 1-based index (number) or a substring
// to match against the first not-yet-done item. Returns count marked.
function _markDone(items, selectors) {
  if (!items || selectors == null) return 0;
  let n = 0;
  for (const sel of (Array.isArray(selectors) ? selectors : [selectors])) {
    let idx = -1;
    if (typeof sel === 'number') idx = sel - 1;
    else {
      const s = String(sel).toLowerCase();
      idx = items.findIndex(i => !i.done && i.text.toLowerCase().includes(s));
    }
    if (idx >= 0 && items[idx] && !items[idx].done) { items[idx].done = true; n++; }
  }
  return n;
}

function update(sessionId, { steps, constraints } = {}) {
  const state = load(sessionId);
  if (!state) return null;
  const marked = _markDone(state.steps, steps) + _markDone(state.constraints, constraints);
  save(sessionId, state);
  return { state, marked };
}

// Compact block of what's LEFT — injected into context each turn. Returns '' if
// there is nothing outstanding (so we never add noise once the task is complete).
function renderPending(state) {
  if (!state) return '';
  const openC = (state.constraints || []).filter(c => !c.done);
  const openS = (state.steps || []).filter(s => !s.done);
  if (!openC.length && !openS.length) return '';
  let out = '[TASK STATE — you recorded these; re-read before acting and do not drop them]';
  if (state.task) out += `\nGoal: ${state.task}`;
  if (openC.length) out += `\nUnsatisfied constraints:\n${openC.map(c => `  - [ ] ${c.text}`).join('\n')}`;
  if (openS.length) out += `\nRemaining steps:\n${openS.map(s => `  - [ ] ${s.text}`).join('\n')}`;
  const dS = (state.steps || []).filter(s => s.done).length;
  const dC = (state.constraints || []).filter(c => c.done).length;
  out += `\n(Progress: ${dS}/${(state.steps || []).length} steps, ${dC}/${(state.constraints || []).length} constraints done. `
    + 'Call task_state action=update to tick items off as you satisfy them.)';
  return out;
}

// Full human/agent-facing view (for the task_state tool's set/update/show return).
function render(state) {
  if (!state || (!state.steps?.length && !state.constraints?.length)) return 'No task state recorded.';
  const fmt = (items) => (items || []).map((i, n) => `  ${i.done ? '[x]' : '[ ]'} ${n + 1}. ${i.text}`).join('\n');
  let out = '';
  if (state.task) out += `Goal: ${state.task}\n`;
  if (state.steps?.length) out += `Plan:\n${fmt(state.steps)}\n`;
  if (state.constraints?.length) out += `Constraints:\n${fmt(state.constraints)}\n`;
  return out.trim();
}

module.exports = { enabled, load, save, clear, setPlan, update, renderPending, render, setBroadcast };
