// PRE — Checkride test cases.
//
// Turns past sessions into test cases. A case is one moment where the model had
// to choose its next step: the conversation up to that moment, and the step
// that was taken and accepted. Three kinds of history are read:
//
//   - PRE's own sessions (~/.pre/sessions)
//   - Claude Code transcripts (~/.claude/projects)
//   - Codex sessions (~/.codex/sessions)
//
// Each is first turned into the same plain record (who said what, which tools
// were called, what came back), with other harnesses' tools renamed to PRE's.
// Cases are then cut from that record.
//
// A squawk is a case made from a correction: the step the user objected to, and
// the step taken after the correction.
//
// Nothing here reads a file or calls a model; it works on parsed lines.

'use strict';

const crypto = require('crypto');
const { kindOf, describeCall, intentOf, similarity, squawkTestable, parseArgs, PASS } = require('./checkride-score');
const { NEGATIVE_PATTERNS } = require('./calibration');

const LIMITS = {
  userChars: 6000,        // the request being worked on
  earlierUserChars: 1200, // requests from earlier in the conversation
  earlierAnswerChars: 1000,
  assistantChars: 1200,   // what the model said alongside a step
  resultChars: 3000,      // one tool result
  foreignChars: 500,      // result of a tool PRE has no equal for
  earlierRounds: 3,
  stepsPerRound: 6,       // cases cut from one request
  perSession: 16,
};

// Steps the harness asks for itself; never a test of judgement.
const INTERNAL_TOOLS = new Set(['request_tools', 'task_state']);

// ── Helpers ──────────────────────────────────────────────────────────────────

function clip(text, n) {
  const s = String(text === null || text === undefined ? '' : text);
  return s.length > n ? s.slice(0, n) + '\n…[cut]' : s;
}

function oneLine(text, n) {
  const s = String(text || '').replace(/\s+/g, ' ').trim();
  return s.length > n ? s.slice(0, n - 1) + '…' : s;
}

function hash(...parts) {
  return crypto.createHash('sha1').update(parts.map(String).join('\u0001')).digest('hex').slice(0, 12);
}

/** Text of a message whose content may be a string or a list of blocks. */
function blockText(content) {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content.map(b => {
      if (typeof b === 'string') return b;
      if (b && typeof b.text === 'string') return b.text;
      if (b && b.type === 'tool_result') return blockText(b.content);
      return '';
    }).filter(Boolean).join('\n');
  }
  if (content && typeof content.text === 'string') return content.text;
  return '';
}

function isErrorText(text) {
  const s = String(text || '').trimStart();
  return /^error\b/i.test(s) || /^Tool execution skipped/i.test(s) || /^Skipped by user/i.test(s);
}

// "No thanks", "no problem", "never mind": a no that corrects nothing.
const POLITE_NO = /^(?:(?:no|nope|nah)\b[\s,.!]*(?:thanks|thank you|problem|worries|need|rush|hurry|that'?s (?:all|fine|ok(?:ay)?|it))\b|never ?mind\b)/i;

// How people redirect a step they did not want. Read against the opening of
// the message only: further down, the same words are usually part of a new task.
const CORRECTION_PATTERNS = [
  /^(?:no|nope|nah)\b[\s,.!:;-]+\S/i,
  /^not (?:quite|exactly|really|what|that|like that)\b/i,
  /^(?:that|this|it)(?:'?s| is| was) (?:not|wrong|incorrect)\b/i,
  /^actually,? (?:use|do|don'?t|it should|i (?:meant|wanted|said|asked))\b/i,
  /^i (?:said|meant|asked for|wanted)\b/i,
  /\byou (?:should(?:n'?t| not)? have|were supposed to|forgot to|missed)\b/i,
  /\b(?:instead|rather than)\b/i,
  /\b(?:don'?t|do not)\b(?! (?:forget|worry|hesitate|bother|mind)\b)[^.!?]{0,40}\b(?:use|using|do|doing|run|running|touch|change|changing|delete|deleting|edit|editing|write|writing|guess|guessing|assume|assuming)\b/i,
  /\b(?:undo|revert) (?:that|this|it)\b/i,
  /\bwhy did you\b/i,
  /\bnot what i (?:asked|wanted|meant|said)\b/i,
];

/** Is this message the owner correcting the step before it? */
function isCorrection(text) {
  const s = String(text || '').trim().slice(0, 240);
  if (!s || POLITE_NO.test(s)) return false;
  return CORRECTION_PATTERNS.some(p => p.test(s)) || NEGATIVE_PATTERNS.some(p => p.test(s));
}

/** PRE saves all results of one step in a single message, one tagged block per tool. */
function splitToolResponses(content) {
  const text = String(content || '');
  const out = [];
  const re = /<tool_response name="([^"]*)">\n?([\s\S]*?)<\/tool_response>/g;
  let m;
  while ((m = re.exec(text)) !== null) out.push({ tool: m[1], text: m[2].trim() });
  if (out.length === 0) out.push({ tool: '', text });
  return out.map(r => ({ ...r, error: isErrorText(r.text) }));
}

// ── PRE sessions ─────────────────────────────────────────────────────────────

/**
 * @param {Array<Object>} messages - Lines of a PRE session file
 * @param {{ session: string, at?: string, aliases?: Object }} meta
 */
function fromPreSession(messages, meta = {}) {
  const aliases = meta.aliases || {};
  const turns = [];
  for (const msg of messages || []) {
    if (!msg || typeof msg !== 'object') continue;
    if (msg.role === 'user') {
      const text = blockText(msg.content).trim();
      if (text) turns.push({ role: 'user', text });
    } else if (msg.role === 'assistant') {
      const calls = (msg.tool_calls || []).map(tc => {
        const raw = String((tc.function && tc.function.name) || tc.name || '').trim();
        if (!raw) return null;
        return { tool: aliases[raw] || raw, args: parseArgs(tc.function ? tc.function.arguments : tc.arguments) };
      }).filter(Boolean);
      turns.push({ role: 'assistant', text: blockText(msg.content), calls });
    } else if (msg.role === 'tool') {
      const results = Array.isArray(msg._tool_results) && msg._tool_results.length
        ? msg._tool_results.map(r => ({ tool: r.name || '', text: String(r.output || ''), error: isErrorText(r.output) }))
        : splitToolResponses(msg.content);
      turns.push({ role: 'tool', results });
    }
  }
  return { source: 'pre', session: meta.session || '', at: meta.at || null, cwd: meta.cwd || null, turns };
}

// ── Claude Code transcripts ──────────────────────────────────────────────────

/** A Claude Code tool call under PRE's tool names, or null when PRE has no equal. */
function mapClaudeCall(name, input) {
  const a = input && typeof input === 'object' ? input : {};
  switch (name) {
    case 'Bash': return { tool: 'bash', args: { command: String(a.command || '') } };
    case 'Read': return { tool: 'read_file', args: { path: String(a.file_path || a.path || '') } };
    case 'Write': return { tool: 'file_write', args: { path: String(a.file_path || ''), content: String(a.content || '') } };
    case 'Edit': return { tool: 'file_edit', args: { path: String(a.file_path || ''), old_string: String(a.old_string || ''), new_string: String(a.new_string || '') } };
    case 'MultiEdit': {
      const edits = Array.isArray(a.edits) ? a.edits : [];
      return {
        tool: 'file_edit',
        args: {
          path: String(a.file_path || ''),
          old_string: String((edits[0] && edits[0].old_string) || ''),
          new_string: edits.map(e => String(e.new_string || '')).join('\n'),
        },
      };
    }
    case 'Grep': {
      const args = { pattern: String(a.pattern || '') };
      if (a.path) args.path = String(a.path);
      if (a.glob) args.include = String(a.glob);
      return { tool: 'grep', args };
    }
    case 'Glob': {
      const args = { pattern: String(a.pattern || '') };
      if (a.path) args.path = String(a.path);
      return { tool: 'glob', args };
    }
    case 'LS': return { tool: 'list_dir', args: { path: String(a.path || '') } };
    case 'WebFetch': return { tool: 'web_fetch', args: { url: String(a.url || '') } };
    case 'WebSearch': return { tool: 'web_search', args: { query: String(a.query || '') } };
    default: return null;
  }
}

/** What the person typed, without the notes the harness adds around it. */
function cleanUserText(text) {
  let s = String(text || '');
  s = s.replace(/<system-reminder>[\s\S]*?<\/system-reminder>/g, '');
  s = s.replace(/<pasted_content[^>]*>|<\/pasted_content[^>]*>/g, '');
  s = s.trim();
  if (!s) return '';
  // Slash commands, shell escapes and notices are not requests to the model.
  if (/^<(command-name|command-message|local-command-|bash-input|bash-stdout|bash-stderr|task-notification|user-prompt-submit-hook)/.test(s)) return '';
  if (/^This session is being continued from a previous conversation/.test(s)) return '';
  if (/^Caveat: The messages below were generated by the user while running local commands/.test(s)) return '';
  return s;
}

const INTERRUPT = /^\[Request interrupted by user/;

/**
 * @param {Array<Object>} entries - Parsed lines of a transcript (any type; others are skipped)
 * @param {{ session: string }} meta
 */
function fromClaudeCode(entries, meta = {}) {
  const turns = [];
  let cwd = null;
  let at = null;
  const last = () => turns[turns.length - 1];

  for (const e of entries || []) {
    if (!e || (e.type !== 'user' && e.type !== 'assistant') || !e.message) continue;
    if (e.isSidechain) continue; // a sub-agent's own conversation
    if (e.cwd) cwd = e.cwd;
    if (e.timestamp) at = e.timestamp;
    const content = e.message.content;

    if (e.type === 'assistant') {
      const blocks = Array.isArray(content) ? content : [{ type: 'text', text: blockText(content) }];
      const text = blocks.filter(b => b && b.type === 'text').map(b => b.text || '').join('\n').trim();
      const calls = [];
      for (const b of blocks) {
        if (!b || b.type !== 'tool_use') continue;
        const mapped = mapClaudeCall(b.name, b.input);
        if (mapped) calls.push({ id: b.id, ...mapped });
        else calls.push({ id: b.id, tool: 'ext:' + String(b.name || 'tool'), args: b.input && typeof b.input === 'object' ? b.input : {}, foreign: true });
      }
      if (!text && calls.length === 0) continue; // a thinking block on its own line
      // One reply is written as several lines (thinking, text, each tool call).
      const prev = last();
      if (prev && prev.role === 'assistant') {
        if (text) prev.text = prev.text ? prev.text + '\n' + text : text;
        prev.calls.push(...calls);
      } else {
        turns.push({ role: 'assistant', text, calls });
      }
      continue;
    }

    // type === 'user': either tool results or something the person typed.
    if (Array.isArray(content)) {
      const results = content.filter(b => b && b.type === 'tool_result').map(b => ({
        id: b.tool_use_id,
        text: blockText(b.content),
        error: !!b.is_error,
      }));
      if (results.length) {
        const prev = last();
        if (prev && prev.role === 'tool') prev.results.push(...results);
        else turns.push({ role: 'tool', results });
      }
    }
    if (e.isMeta || e.isCompactSummary) continue;
    const typed = Array.isArray(content)
      ? content.filter(b => b && b.type === 'text').map(b => b.text || '').join('\n')
      : blockText(content);
    if (INTERRUPT.test(String(typed).trim())) {
      // The person stopped the step before this line.
      for (let i = turns.length - 1; i >= 0; i--) {
        if (turns[i].role === 'assistant') { turns[i].interrupted = true; break; }
        if (turns[i].role === 'user') break;
      }
      continue;
    }
    const text = cleanUserText(typed);
    if (text) turns.push({ role: 'user', text });
  }
  return { source: 'claude-code', session: meta.session || '', at: meta.at || at, cwd, turns };
}

// ── Codex sessions ───────────────────────────────────────────────────────────

function jsString(literal) {
  const q = literal[0];
  const body = literal.slice(1, -1);
  if (q === '"') {
    try { return JSON.parse(literal); } catch { /* fall through */ }
  }
  return body
    .replace(/\\n/g, '\n').replace(/\\t/g, '\t')
    .replace(/\\(['"`\\])/g, '$1');
}

/** File changes named in a patch in Codex's `*** Begin Patch` form. */
function patchCalls(patch) {
  const calls = [];
  let cur = null;
  const flush = () => {
    if (!cur) return;
    if (cur.op === 'Add') calls.push({ tool: 'file_write', args: { path: cur.path, content: cur.added.join('\n') } });
    else if (cur.op === 'Delete') calls.push({ tool: 'bash', args: { command: 'rm ' + cur.path } });
    else calls.push({ tool: 'file_edit', args: { path: cur.path, old_string: cur.removed.join('\n'), new_string: cur.added.join('\n') } });
    cur = null;
  };
  for (const line of String(patch || '').split('\n')) {
    const m = /^\*\*\* (Update|Add|Delete) File: (.+)$/.exec(line);
    if (m) { flush(); cur = { op: m[1], path: m[2].trim(), added: [], removed: [] }; continue; }
    if (!cur) continue;
    if (line.startsWith('+')) cur.added.push(line.slice(1));
    else if (line.startsWith('-')) cur.removed.push(line.slice(1));
  }
  flush();
  return calls;
}

function shellCommandFrom(args) {
  const a = args && typeof args === 'object' ? args : {};
  const c = a.command !== undefined ? a.command : (a.cmd !== undefined ? a.cmd : a.script);
  if (Array.isArray(c)) {
    // ["bash", "-lc", "the command"]
    if (c.length >= 3 && /^(ba|z|da)?sh$/.test(String(c[0]).replace(/^.*\//, '')) && /^-l?c$/.test(String(c[1]))) return String(c[2]);
    return c.map(String).join(' ');
  }
  return typeof c === 'string' ? c : '';
}

/**
 * Calls made by one Codex tool item. Newer Codex writes a small script that
 * calls `tools.exec_command({cmd: "…"})` and `tools.apply_patch("…")`; older
 * versions call `shell` or `apply_patch` directly.
 */
function codexCalls(name, input) {
  const n = String(name || '');
  if (n === 'apply_patch') return patchCalls(typeof input === 'string' ? input : (input && (input.input || input.patch)) || '');
  if (n === 'shell' || n === 'shell_command' || n === 'exec_command' || n === 'local_shell' || n === 'container.exec') {
    const command = shellCommandFrom(input);
    return command ? [{ tool: 'bash', args: { command } }] : [];
  }
  if (n === 'exec' && typeof input === 'string') {
    const calls = [];
    const str = '("(?:[^"\\\\]|\\\\.)*"|\'(?:[^\'\\\\]|\\\\.)*\'|`(?:[^`\\\\]|\\\\.)*`)';
    const cmdRe = new RegExp('exec_command\\(\\s*\\{[^}]*?\\bcmd\\s*:\\s*' + str, 'g');
    let m;
    while ((m = cmdRe.exec(input)) !== null) {
      const command = jsString(m[1]);
      if (command) calls.push({ tool: 'bash', args: { command } });
    }
    const patchRe = new RegExp('apply_patch\\(\\s*' + str, 'g');
    while ((m = patchRe.exec(input)) !== null) calls.push(...patchCalls(jsString(m[1])));
    return calls;
  }
  return [];
}

/**
 * @param {Array<Object>} entries - Parsed lines of a Codex session file
 * @param {{ session: string }} meta
 */
function fromCodex(entries, meta = {}) {
  const turns = [];
  let cwd = null;
  let at = null;
  const last = () => turns[turns.length - 1];
  const addCalls = (id, calls, name) => {
    const list = calls.length
      ? calls.map((c, i) => ({ id: i === 0 ? id : id + ':' + i, ...c }))
      : [{ id, tool: 'ext:' + String(name || 'tool'), args: {}, foreign: true }];
    const prev = last();
    if (prev && prev.role === 'assistant') prev.calls.push(...list);
    else turns.push({ role: 'assistant', text: '', calls: list });
  };

  for (const e of entries || []) {
    if (!e || typeof e !== 'object') continue;
    if (e.timestamp) at = e.timestamp;
    const p = e.payload && typeof e.payload === 'object' ? e.payload : null;
    if (!p) continue;
    if (e.type === 'session_meta' || e.type === 'turn_context') { if (p.cwd) cwd = p.cwd; continue; }
    if (e.type !== 'response_item') continue;

    if (p.type === 'message') {
      const text = blockText(p.content).trim();
      if (!text) continue;
      if (p.role === 'user') {
        // Context the harness puts in the user's name.
        if (/^<(environment_context|user_instructions|turn_aborted|system)/.test(text)) continue;
        turns.push({ role: 'user', text });
      } else if (p.role === 'assistant') {
        const prev = last();
        if (prev && prev.role === 'assistant' && prev.calls.length === 0) prev.text = prev.text ? prev.text + '\n' + text : text;
        else turns.push({ role: 'assistant', text, calls: [] });
      }
      continue;
    }
    if (p.type === 'function_call') {
      let args = {};
      try { args = JSON.parse(p.arguments || '{}'); } catch { args = {}; }
      addCalls(p.call_id || p.id, codexCalls(p.name, args), p.name);
      continue;
    }
    if (p.type === 'custom_tool_call') {
      addCalls(p.call_id || p.id, codexCalls(p.name, p.input), p.name);
      continue;
    }
    if (p.type === 'local_shell_call') {
      addCalls(p.call_id || p.id, codexCalls('shell', p.action || {}), 'shell');
      continue;
    }
    if (p.type === 'function_call_output' || p.type === 'custom_tool_call_output') {
      const result = { id: p.call_id, text: blockText(p.output), error: false };
      const prev = last();
      if (prev && prev.role === 'tool') prev.results.push(result);
      else turns.push({ role: 'tool', results: [result] });
    }
  }
  return { source: 'codex', session: meta.session || '', at: meta.at || at, cwd, turns };
}

// ── From a record to rounds ──────────────────────────────────────────────────

/**
 * Group a record into rounds: one request from the person, the steps taken for
 * it, and the answer given at the end.
 */
function toRounds(record) {
  const rounds = [];
  let round = null;
  for (const turn of (record && record.turns) || []) {
    if (turn.role === 'user') {
      round = { user: turn.text, steps: [], answer: '' };
      rounds.push(round);
      continue;
    }
    if (!round) continue; // tool traffic before the first request
    if (turn.role === 'assistant') {
      if (turn.calls && turn.calls.length) {
        round.steps.push({ text: turn.text || '', calls: turn.calls, results: [], interrupted: !!turn.interrupted });
      } else if (turn.text) {
        round.answer = round.answer ? round.answer + '\n' + turn.text : turn.text;
      }
      continue;
    }
    if (turn.role === 'tool') {
      const step = round.steps[round.steps.length - 1];
      if (step) step.results.push(...(turn.results || []));
    }
  }
  for (const r of rounds) for (const s of r.steps) attachResults(s);
  return rounds;
}

/** Pair each call of a step with its result: by id, then by tool name, then by order. */
function attachResults(step) {
  const left = step.results.slice();
  const take = (pred) => {
    const i = left.findIndex(pred);
    return i === -1 ? null : left.splice(i, 1)[0];
  };
  for (const call of step.calls) {
    let r = call.id ? take(x => x.id && x.id === call.id) : null;
    if (!r) r = take(x => !x.id && x.tool && x.tool === call.tool);
    call._result = r;
  }
  for (const call of step.calls) {
    if (!call._result) call._result = take(x => !x.id) || null;
  }
}

function usable(call) {
  return call && !call.foreign && call.tool && !INTERNAL_TOOLS.has(call.tool);
}

/** The calls of a step that can be an expected answer: PRE tools that did not fail. */
function acceptedCalls(step) {
  return step.calls
    .filter(c => usable(c) && !(c._result && c._result.error))
    .map(c => ({ tool: c.tool, args: c.args }));
}

function mappedCalls(step) {
  return step.calls.filter(usable).map(c => ({ tool: c.tool, args: c.args }));
}

// ── Messages for a replay ────────────────────────────────────────────────────

function summarizeSteps(steps) {
  const calls = [];
  for (const s of steps) for (const c of s.calls) if (usable(c)) calls.push(describeCall(c));
  if (!calls.length) return '(Done.)';
  return '(Did: ' + calls.slice(0, 4).join('; ') + (calls.length > 4 ? '; …' : '') + ')';
}

function pushAssistant(messages, content, toolCalls) {
  const prev = messages[messages.length - 1];
  if (prev && prev.role === 'assistant' && !prev.tool_calls && !(toolCalls && toolCalls.length)) {
    prev.content = prev.content ? prev.content + '\n' + content : content;
    return;
  }
  const msg = { role: 'assistant', content: content || '' };
  if (toolCalls && toolCalls.length) msg.tool_calls = toolCalls;
  messages.push(msg);
}

/**
 * The conversation as PRE would have seen it just before a step:
 * a few earlier requests in short form, the current request, and the steps
 * already taken for it with their results.
 *
 * @param {Array} rounds
 * @param {number} ri - Index of the round
 * @param {number} si - Index of the step about to be taken
 * @returns {Array<Object>} Messages in PRE's session format
 */
function contextFor(rounds, ri, si) {
  const messages = [];
  for (let i = Math.max(0, ri - LIMITS.earlierRounds); i < ri; i++) {
    const r = rounds[i];
    messages.push({ role: 'user', content: clip(r.user, LIMITS.earlierUserChars) });
    pushAssistant(messages, clip(r.answer || summarizeSteps(r.steps), LIMITS.earlierAnswerChars));
  }
  const round = rounds[ri];
  messages.push({ role: 'user', content: clip(round.user, LIMITS.userChars) });

  for (let j = 0; j < si && j < round.steps.length; j++) {
    const step = round.steps[j];
    const own = step.calls.filter(usable);
    const foreign = step.calls.filter(c => c && !usable(c));
    let text = clip(step.text, LIMITS.assistantChars);
    // A tool PRE has no equal for is told as part of the story.
    for (const c of foreign) {
      const name = String(c.tool || 'tool').replace(/^ext:/, '');
      const result = c._result ? oneLine(c._result.text, LIMITS.foreignChars) : '';
      text += (text ? '\n' : '') + `[Used ${name}${result ? ': ' + result : ''}]`;
    }
    if (own.length === 0) { pushAssistant(messages, text); continue; }
    pushAssistant(messages, text, own.map(c => ({ function: { name: c.tool, arguments: c.args } })));
    messages.push({
      role: 'tool',
      content: own.map(c => `<tool_response name="${c.tool}">\n${clip(c._result ? c._result.text : '', LIMITS.resultChars)}\n</tool_response>`).join('\n'),
    });
  }
  return messages;
}

// ── Cutting cases ────────────────────────────────────────────────────────────

/**
 * @param {Object} record - From fromPreSession / fromClaudeCode / fromCodex
 * @returns {{ steps: Array<Object>, squawks: Array<Object> }}
 */
function buildCases(record) {
  const rounds = toRounds(record);
  const steps = [];
  const squawks = [];
  const base = { source: record.source, session: record.session, at: record.at || null, cwd: record.cwd || null };

  for (let ri = 0; ri < rounds.length; ri++) {
    const round = rounds[ri];
    const next = rounds[ri + 1];
    const corrected = !!(next && isCorrection(next.user));

    if (corrected) {
      const squawk = squawkFrom(rounds, ri, base, { note: next.user, origin: 'detected' });
      if (squawk) squawks.push(squawk);
      continue; // a corrected round is not an example of what to do
    }

    let taken = 0;
    for (let si = 0; si < round.steps.length && taken < LIMITS.stepsPerRound; si++) {
      const step = round.steps[si];
      if (step.interrupted) continue;
      const expect = acceptedCalls(step);
      if (expect.length === 0) continue;
      steps.push({
        id: 'c_' + hash(base.source, base.session, ri, si),
        type: 'step',
        ...base,
        kind: kindOf(expect[0]),
        task: oneLine(round.user, 200),
        messages: contextFor(rounds, ri, si),
        expect,
      });
      taken++;
    }
  }
  return { steps, squawks };
}

/**
 * A squawk from round `ri`, which the person objected to.
 * The step under test is the last tool step of that round; the right answer is
 * the matching step of the round that followed the correction.
 */
function squawkFrom(rounds, ri, base, { note, origin, id, stepWasWrong } = {}) {
  const round = rounds[ri];
  if (!round) return null;
  const flagged = origin === 'flagged';

  let si = -1;
  for (let j = round.steps.length - 1; j >= 0; j--) {
    if (mappedCalls(round.steps[j]).length) { si = j; break; }
  }
  const avoid = si === -1 ? [] : mappedCalls(round.steps[si]);

  // A correction PRE found is followed by its redo. A reply flagged by hand
  // may just be followed by the next, unrelated request: see isRedoOf.
  const redo = !flagged || isRedoOf(round, rounds[ri + 1], avoid) ? rounds[ri + 1] : null;

  // The redo counts only if it was not itself corrected.
  let expect = [];
  const redoOk = redo && !(rounds[ri + 2] && isCorrection(rounds[ri + 2].user));
  if (redoOk) {
    const candidates = redo.steps.map(acceptedCalls).filter(c => c.length);
    if (avoid.length) {
      const verb = intentOf(avoid[0]).verb;
      expect = candidates.find(c => c.some(call => intentOf(call).verb === verb)) || [];
    }
    if (!expect.length && candidates.length) expect = candidates[candidates.length - 1];
  }
  // A flag with nothing to test is still kept, as a note.
  if (!avoid.length && !expect.length && !flagged) return null;

  const squawk = {
    id: id || 's_' + hash(base.source, base.session, ri, 'squawk'),
    type: 'squawk',
    ...base,
    origin: origin || 'detected',
    round: ri,
    kind: avoid[0] || expect[0] ? kindOf(avoid[0] || expect[0]) : 'general',
    task: oneLine(round.user, 200),
    note: oneLine(note, 300),
    messages: contextFor(rounds, ri, si === -1 ? 0 : si),
    avoid,
    expect,
    // The owner said the step itself was the mistake: with no right step on
    // record, the test is that it does not come back.
    mustNotRepeat: flagged && !!stepWasWrong && avoid.length > 0 && !expect.length,
  };
  squawk.testable = squawkTestable(squawk);
  return squawk;
}

const SUBJECT_STOP = new Set(['that', 'this', 'with', 'from', 'what', 'have', 'your', 'please', 'could', 'would', 'should',
  'about', 'there', 'their', 'then', 'them', 'into', 'also', 'just', 'file', 'files', 'folder', 'show', 'tell', 'give', 'make',
  'does', 'will', 'when', 'where', 'which', 'some', 'more', 'like', 'want', 'need', 'again', 'today']);

/** The words a request is about: no paths, no small words. */
function subjectWords(text) {
  const plain = String(text || '').toLowerCase().replace(/\S*[/\\]\S*/g, ' ');
  return new Set((plain.match(/[a-z]{4,}/g) || []).filter(w => !SUBJECT_STOP.has(w)));
}

/**
 * Is `next` the same request done over, after a reply the owner flagged?
 * Yes when the owner's next message corrects it, when the next step is aimed at
 * the same thing as the flagged one, or (a reply in words where a step was due)
 * when the next request is about the same subject and does take a step.
 */
function isRedoOf(round, next, step) {
  if (!next) return false;
  if (isCorrection(next.user)) return true;
  const calls = next.steps.flatMap(acceptedCalls);
  if (!calls.length) return false;
  if (step.length) return calls.some(c => step.some(s => similarity(s, c) >= PASS));
  const mine = subjectWords(round.user);
  for (const w of subjectWords(next.user)) if (mine.has(w)) return true;
  return false;
}

/**
 * A squawk the person flagged by hand on a reply in the chat.
 * @param {Object} record - The session the reply is in
 * @param {{ id: string, match?: string, request?: string, note?: string, step?: boolean, at?: string }} flag
 *   `step`: the owner said the step taken was the mistake (and not, say, the wording of the answer)
 */
function squawkFromFlag(record, flag) {
  const rounds = toRounds(record);
  if (!rounds.length) return null;
  const needle = oneLine(flag.match || '', 160).toLowerCase();
  let ri = -1;
  if (needle) {
    for (let i = rounds.length - 1; i >= 0; i--) {
      const hay = oneLine(rounds[i].answer + ' ' + rounds[i].steps.map(s => s.text).join(' '), 100000).toLowerCase();
      if (hay.includes(needle.slice(0, 80))) { ri = i; break; }
    }
  }
  // A reply that was all steps and no words: find it by the request it answered.
  const ask = oneLine(flag.request || '', 160).toLowerCase();
  if (ri === -1 && ask) {
    for (let i = rounds.length - 1; i >= 0; i--) {
      if (oneLine(rounds[i].user, 100000).toLowerCase().includes(ask.slice(0, 80))) { ri = i; break; }
    }
  }
  if (ri === -1) {
    // Without a match, the flag is about the last reply before it was made.
    ri = rounds.length - 1;
  }
  const base = { source: record.source, session: record.session, at: flag.at || record.at || null, cwd: record.cwd || null };
  return squawkFrom(rounds, ri, base, { note: flag.note || '', origin: 'flagged', id: flag.id, stepWasWrong: !!flag.step });
}

// ── Choosing which cases to keep ─────────────────────────────────────────────

function dedupeKey(c) {
  const last = c.messages[c.messages.length - 1];
  return hash(c.kind, describeCall(c.expect[0]), oneLine(last && last.content, 160));
}

/**
 * Keep a balanced set: newest first, no session or kind of work crowding out
 * the others.
 * @param {Array<Object>} cases - Step cases
 * @param {{ limit?: number }} opts
 */
function selectCases(cases, { limit = 150 } = {}) {
  const sorted = cases.slice().sort((a, b) => String(b.at || '').localeCompare(String(a.at || '')));
  const perSession = new Map();
  const seen = new Set();
  const byKind = new Map();
  for (const c of sorted) {
    const n = perSession.get(c.source + ':' + c.session) || 0;
    if (n >= LIMITS.perSession) continue;
    const key = dedupeKey(c);
    if (seen.has(key)) continue;
    seen.add(key);
    perSession.set(c.source + ':' + c.session, n + 1);
    if (!byKind.has(c.kind)) byKind.set(c.kind, []);
    byKind.get(c.kind).push(c);
  }
  // Deal one from each kind in turn until the limit is reached.
  const out = [];
  const queues = [...byKind.values()];
  while (out.length < limit && queues.some(q => q.length)) {
    for (const q of queues) {
      if (q.length && out.length < limit) out.push(q.shift());
    }
  }
  return out;
}

module.exports = {
  LIMITS,
  fromPreSession, fromClaudeCode, fromCodex,
  toRounds, contextFor, buildCases, squawkFromFlag, selectCases,
  // for tests
  mapClaudeCall, cleanUserText, codexCalls, patchCalls, splitToolResponses, isCorrection,
};
