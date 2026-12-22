// PRE — where the user's desktop is
//
// The desktop tools (the `computer` tool, screenshots, windows, the clipboard,
// opening an app, notifications) need the user's screen session. This module
// is the one place that knows where that session is:
//
//   'local'  on this machine — the ordinary install
//   'host'   on the computer this PRE runs on, reached through the host
//            bridge — a PRE in a container (a holon deck) with a helper
//            connected from the user's session
//   'none'   nowhere this PRE can reach — a container or a server with no
//            helper connected
//
// The tool list, the system prompt and the tool dispatcher all ask here, so
// the model is offered desktop tools only where they can work, is told which
// computer they act on, and gets a plain reason when there is none.

const platform = require('./platform');
const hostBridge = require('./host-bridge');
const local = require('./tools/desktop-local');

const TOOLS = local.TOOLS;
const FAMILY = { macos: 'macOS', windows: 'Windows', linux: 'Linux' };

let _localDesc = null;
let _localAt = 0;
/** What this machine offers. Looked up at most every few seconds (it runs `which`). */
function localDescription() {
  const now = Date.now();
  if (!_localDesc || now - _localAt > 10000) {
    _localDesc = local.describe();
    _localAt = now;
  }
  return _localDesc;
}

function where() {
  if (hostBridge.connected()) return 'host';
  return localDescription().session.ok ? 'local' : 'none';
}

/** Why there is no desktop, in words for the model and the page. */
function reason() {
  if (where() !== 'none') return '';
  const base = localDescription().session.reason || 'this PRE has no screen';
  if (hostBridge.configured()) {
    return `${base}, and the helper that connects the user's own computer (the PRE host bridge) is not running there right now`;
  }
  return base;
}

/**
 * The desktop PRE can use right now:
 *   { where, os, label, tools: [names], computer: { available, elementControl, tool, prompt } | { available: false, reason } }
 */
function describe() {
  const w = where();
  if (w === 'host') {
    const h = hostBridge.hello();
    return { where: 'host', os: h.os, label: h.label, tools: h.tools, computer: h.computer, permissions: h.permissions };
  }
  const d = localDescription();
  if (w === 'local') return { where: 'local', os: d.os, label: d.label, tools: d.tools, computer: d.computer };
  return { where: 'none', os: d.os, label: d.label, tools: [], computer: { available: false, reason: reason() }, reason: reason() };
}

/** Is this tool offered to the model right now? (Tools that are not desktop tools: always.) */
function offers(name) {
  if (!TOOLS.includes(name)) return true;
  return describe().tools.includes(name);
}

/**
 * Run a desktop tool wherever the desktop is. Returns the tool's result text.
 *   ctx.confirm(detail), ctx.signal — as for the computer tool
 */
/**
 * For request_tools: a tool domain names every tool it can hold. Of `names`,
 * which exist here, and — when desktop tools are among those that do not —
 * a sentence for the model saying why: { names, missing, note }.
 */
function usable(names) {
  const here = names.filter((n) => offers(n));
  const missing = names.filter((n) => !offers(n));
  let note = '';
  if (missing.length) {
    const w = where();
    if (w === 'none') note = `Not available here: ${missing.join(', ')} — ${reason()}. Tell the user in a sentence; do not look for a display.`;
    // The helper on the user's computer decides what it offers (its own allow-list).
    else if (w === 'host') note = `The user's computer (${describe().label || 'through the host bridge'}) does not offer: ${missing.join(', ')}.`;
    else note = `Not available on this computer: ${missing.join(', ')}.`;
  }
  return { names: here, missing, note };
}

async function run(name, args, ctx = {}) {
  const w = where();
  if (w === 'host') return hostBridge.call(name, args, ctx);
  if (w === 'local') return local.run(name, args, ctx);
  return `Error: ${name} is not possible here: ${reason()}. Tell the user in a sentence; do not look for a display.`;
}

/** A new message from the user: re-arm desktop control after a failsafe stop. */
function reset() {
  if (where() === 'host') hostBridge.reset();
  else if (where() === 'local') local.reset();
}

/** The reply is finished: give the keyboard back to the app the user was in. */
function turnDone() {
  if (where() === 'host') hostBridge.turnDone();
  else if (where() === 'local') local.turnDone();
}

/** The last `computer` call in a replayable form (labels, not element numbers). */
function recordable(args) {
  return where() === 'host' ? hostBridge.recordable(args) : local.recordable(args);
}

/** For /api/status and the page. No paths, nothing private. */
function status() {
  const d = describe();
  return {
    where: d.where,
    os: d.os,
    label: d.label,
    computer: d.computer.available ? (d.computer.elementControl ? 'elements' : 'pixels') : 'none',
    reason: d.where === 'none' ? reason() : (d.computer.available ? '' : d.computer.reason || ''),
    container: platform.inContainer(),
    bridge: hostBridge.status(),
    permissions: d.permissions || null,
  };
}

/**
 * What the system prompt says about the desktop: nothing extra on an
 * ordinary install; which computer the desktop tools act on when they go
 * through the host bridge; and that there is none, when there is none.
 * (The computer tool's own guidance is added by context.js from describe().)
 */
function promptBlock() {
  const d = describe();
  const here = platform.inContainer() ? 'a container' : 'a machine with no screen';
  if (d.where === 'host') {
    const names = d.tools.map((t) => `\`${t}\``).join(', ');
    return `\nTHE USER'S COMPUTER (${d.label}):\n`
      + `You run in ${here}; the user's own computer is a different place, reached through the PRE host bridge.\n`
      + `- These tools act on the user's computer — its screen, windows, apps and clipboard: ${names}.\n`
      + `- Everything else — \`bash\`, the file tools, the headless \`browser\` — runs where you are, not on the user's computer. The two do not share files or programs: a path there does not exist here, and a shell command here cannot see or start an app there.\n`
      + `- So for anything on the user's screen use the tools listed above, and name things the way ${FAMILY[d.os] || d.label} does (its apps, its keys).\n`
      + (d.computer.available ? '' : `- The \`computer\` tool is not available there: ${d.computer.reason || 'the helper did not say why'}. Say so if the user asks you to operate an app.\n`);
  }
  if (d.where === 'none') {
    return `\nNO DESKTOP:\n`
      + `You cannot see or operate the user's screen: ${reason()}. You have no screenshot, window, clipboard or app tools here.\n`
      + `- If the user asks for something on their screen (a screenshot, a window, an app), say this plainly in a sentence or two and offer what you can do instead. Do not run commands to look for a display.\n`
      + (platform.inContainer()
        ? `- The way to give this PRE the user's desktop is the PRE host bridge: a small helper (\`pre-host-bridge\`) that runs on the user's own computer. On a holon deck it is switched on by installing the deck with \`--desktop\`. Mention it once if it helps.\n`
        : '');
  }
  return '';
}

/** Tell listeners (the page) when the desktop comes or goes. */
function onChange(fn) {
  hostBridge.on('change', () => { try { fn(status()); } catch { /* a listener's problem */ } });
}

module.exports = {
  TOOLS, where, reason, describe, offers, usable, run, reset, turnDone, recordable, status, promptBlock, onChange,
  _forget() { _localDesc = null; _localAt = 0; },
};
