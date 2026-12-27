// PRE Web GUI — Session Context Compaction
//
// Keeps a long conversation inside the model's window. The session file is
// never rewritten: it stays the full transcript for the history view, search,
// skills and training. What changes is the copy sent to the model, in two
// steps, cheapest first:
//
//   1. Trim   Old tool results (file contents, pages, screen reads) are cut to
//             their first lines. No model call. Often this is enough.
//   2. Fold   Everything before a recent tail is folded into a running summary.
//             All of it is read, in chunks sized to the model's window, and
//             each later compaction updates the summary with only the messages
//             added since: the summary is saved beside the session
//             (~/.pre/compaction/) with how far it reaches.
//
// The tail is sized in tokens and never starts on a tool result, so a tool
// call is not separated from its answer. The last request the user made before
// the tail is carried word for word.
//
// Settings (all optional): ~/.pre/compaction.json
//   { "threshold": 0.8, "keep_recent_tokens": 24000, "trim_tool_results": true }
// or the environment: PRE_COMPACT_THRESHOLD, PRE_COMPACT_KEEP_TOKENS,
// PRE_COMPACT_TRIM=0.

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const contextWindow = require('./context-window');
const { PRE_DIR } = require('./constants');

// ── Token Estimation ──────────────────────────────────────────────────────────

// Char→token ratio, calibrated at runtime from actual Ollama prompt_eval_count.
// Starts at 3.5 (reasonable default for Gemma-class models), then adjusts toward
// reality using exponential moving average. Avoids over/under-triggering compression.
let charsPerToken = 3.5;
const CALIBRATION_ALPHA = 0.15; // Smoothing factor — responsive but stable
let calibrationSamples = 0;

function estimateTokens(text) {
  if (!text) return 0;
  return Math.ceil(String(text).length / charsPerToken);
}

/**
 * Calibrate the token estimator using actual Ollama stats.
 * Call after each inference with the messages sent and the actual token count.
 * @param {Array} messages - Messages that were sent to Ollama
 * @param {number} actualTokens - prompt_eval_count from Ollama response
 */
function calibrate(messages, actualTokens) {
  if (!actualTokens || actualTokens < 100) return; // Too few tokens to be meaningful
  // Estimate total chars in the messages
  let totalChars = 0;
  for (const m of messages) {
    if (m.content) totalChars += String(m.content).length;
    if (m.tool_calls) totalChars += JSON.stringify(m.tool_calls).length;
    if (m.thinking) totalChars += String(m.thinking).length;
  }
  if (totalChars < 100) return;

  const observedRatio = totalChars / actualTokens;
  if (observedRatio < 1 || observedRatio > 10) return; // Sanity bounds

  if (calibrationSamples === 0) {
    // First sample: jump to observed value (fast convergence on session start)
    charsPerToken = observedRatio;
  } else {
    // EMA: blend toward observed ratio
    charsPerToken = charsPerToken * (1 - CALIBRATION_ALPHA) + observedRatio * CALIBRATION_ALPHA;
  }
  calibrationSamples++;
}

function messageTokens(m) {
  let total = estimateTokens(m.content);
  // Tool calls in assistant messages add overhead
  if (m.tool_calls) total += estimateTokens(JSON.stringify(m.tool_calls));
  // Thinking tokens count toward context too
  if (m.thinking) total += estimateTokens(m.thinking);
  return total;
}

function estimateMessageTokens(messages) {
  let total = 0;
  for (const m of messages) total += messageTokens(m);
  return total;
}

// ── Budget Constants ──────────────────────────────────────────────────────────

const SYSTEM_PROMPT_TOKENS = 3000;   // System prompt + memory context
const OUTPUT_RESERVE = 32768;        // Room kept for the reply when the connection sets no limit
const OUTPUT_RESERVE_MAX = 65536;    // The most the tool loop ever asks for (tools.js)
const TOOL_TOKENS_PER_DOMAIN = 1500; // ~1500 tokens per activated domain
const CORE_TOOL_TOKENS = 3000;       // Core tools overhead

// The tail always holds at least this many messages (3 user-assistant pairs)...
const KEEP_RECENT_TURNS = 6;
// ...and at least this many tokens, or a quarter of the budget when that is less.
const KEEP_RECENT_TOKENS = 24000;

// Compaction starts when the conversation exceeds this fraction of the budget
const COMPRESSION_THRESHOLD = 0.80;

// Trimming old tool results
const TRIM_MIN_CHARS = 1200;   // shorter results are left alone
const TRIM_KEEP_CHARS = 400;   // what stays of a trimmed result

// Folding
const SUMMARY_MAX_TOKENS = 6000;       // a model that reasons first spends part of this before it writes
const CHUNK_MAX_TOKENS = 60000;        // per summarizing request, however large the window
const RENDER_MAX_CHARS = 6000;         // one message, as the summarizer sees it
const PINNED_MAX_CHARS = 4000;         // the carried user request

const SUMMARY_PREFIX = '[Compressed conversation context';

// ── Settings ──────────────────────────────────────────────────────────────────

function settings() {
  let file = {};
  try {
    const parsed = JSON.parse(fs.readFileSync(path.join(PRE_DIR, 'compaction.json'), 'utf-8').replace(/^\uFEFF/, ''));
    if (parsed && typeof parsed === 'object') file = parsed;
  } catch { /* no file: defaults */ }
  const num = (...values) => {
    for (const v of values) {
      const n = typeof v === 'string' && v.trim() ? Number(v) : v;
      if (typeof n === 'number' && Number.isFinite(n)) return n;
    }
    return null;
  };
  const env = process.env;
  let threshold = num(env.PRE_COMPACT_THRESHOLD, file.threshold);
  if (threshold !== null && threshold > 1 && threshold <= 100) threshold /= 100; // "80" means 80%
  if (threshold === null || threshold < 0.2 || threshold > 0.95) threshold = COMPRESSION_THRESHOLD;
  let keepTokens = num(env.PRE_COMPACT_KEEP_TOKENS, file.keep_recent_tokens);
  if (keepTokens === null || keepTokens < 500) keepTokens = KEEP_RECENT_TOKENS;
  let trim = file.trim_tool_results !== false;
  if (env.PRE_COMPACT_TRIM !== undefined && env.PRE_COMPACT_TRIM !== '') trim = !/^(0|false|off|no)$/i.test(env.PRE_COMPACT_TRIM);
  return { threshold, keepTokens: Math.floor(keepTokens), trim };
}

/** Tokens to keep free for the reply: the connection's own limit where it has one. */
function outputReserve(ctx) {
  let reserve = OUTPUT_RESERVE;
  try {
    const getActiveProvider = require('./ollama').getActiveProvider;
    const p = typeof getActiveProvider === 'function' ? getActiveProvider() : null;
    if (p && ['openai', 'azure', 'anthropic', 'gemini'].includes(p.type)) {
      reserve = Math.min(OUTPUT_RESERVE_MAX, parseInt(p.max_tokens, 10) || 4096);
    }
  } catch { /* no provider to ask: the default */ }
  return Math.min(reserve, Math.floor(ctx / 2));
}

/** What the conversation itself may take, in tokens. */
function historyBudget(activeDomainCount = 0) {
  const ctx = contextWindow.current();
  const toolTokens = CORE_TOOL_TOKENS + (activeDomainCount * TOOL_TOKENS_PER_DOMAIN);
  const budget = ctx - (SYSTEM_PROMPT_TOKENS + toolTokens + outputReserve(ctx));
  // A small window is used up by the fixed parts; the conversation still gets a quarter.
  return { ctx, budget: Math.max(budget, Math.floor(ctx / 4)) };
}

// ── Saved state ───────────────────────────────────────────────────────────────
// { covered, mark, summary, pinned, trimmed, at }
//   covered  how many of the session's messages the summary stands for
//   mark     fingerprint of the last of them, to notice a rewound or replaced session
//   trimmed  tool results before this index are sent trimmed

const _states = new Map();
const EMPTY = Object.freeze({ covered: 0, mark: '', summary: '', pinned: '', trimmed: 0 });

function stateFile(sessionId) {
  const id = String(sessionId);
  const safe = id.replace(/[^A-Za-z0-9._-]/g, '_').slice(0, 80);
  const hash = crypto.createHash('sha1').update(id).digest('hex').slice(0, 10);
  return path.join(PRE_DIR, 'compaction', `${safe}.${hash}.json`);
}

function fingerprint(m) {
  if (!m) return '';
  const content = typeof m.content === 'string' ? m.content : JSON.stringify(m.content || '');
  return crypto.createHash('sha1').update(`${m.role}\n${content.length}\n${content.slice(0, 2000)}`).digest('hex').slice(0, 16);
}

function readState(sessionId) {
  if (_states.has(sessionId)) return _states.get(sessionId);
  let st = EMPTY;
  try {
    const raw = JSON.parse(fs.readFileSync(stateFile(sessionId), 'utf-8'));
    if (raw && typeof raw === 'object') {
      st = {
        covered: Number.isInteger(raw.covered) && raw.covered > 0 ? raw.covered : 0,
        mark: typeof raw.mark === 'string' ? raw.mark : '',
        summary: typeof raw.summary === 'string' ? raw.summary : '',
        pinned: typeof raw.pinned === 'string' ? raw.pinned : '',
        trimmed: Number.isInteger(raw.trimmed) && raw.trimmed > 0 ? raw.trimmed : 0,
      };
    }
  } catch { /* none saved */ }
  _states.set(sessionId, st);
  return st;
}

function writeState(sessionId, st) {
  _states.set(sessionId, st);
  try {
    const file = stateFile(sessionId);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    const tmp = `${file}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify({ session: String(sessionId), ...st, at: new Date().toISOString() }, null, 2) + '\n');
    fs.renameSync(tmp, file);
  } catch (err) {
    console.log(`[compression] Could not save the summary for ${sessionId}: ${err.message}`);
  }
}

/** Forget what was saved for a session (it was deleted). */
function forget(sessionId) {
  _states.delete(sessionId);
  try { fs.unlinkSync(stateFile(sessionId)); } catch { /* nothing saved */ }
}

/** The saved state, if it still describes these messages. */
function loadState(sessionId, messages) {
  let st = readState(sessionId);
  if (st.covered) {
    const fits = st.summary && st.covered <= messages.length && fingerprint(messages[st.covered - 1]) === st.mark;
    if (!fits) {
      // The session was rewound past the summary, or is another conversation under the same name.
      console.log(`[compression] Session ${sessionId}: the saved summary no longer matches the session; starting over.`);
      st = EMPTY;
      forget(sessionId);
    }
  }
  if (st.trimmed > messages.length) st = { ...st, trimmed: st.covered };
  return st;
}

// ── The copy the model sees ───────────────────────────────────────────────────

function summaryMessage(st) {
  let content = `${SUMMARY_PREFIX} — ${st.covered} earlier messages summarized]\n\n${st.summary}`;
  if (st.pinned) content += `\n\nA recent message from the user before this point, word for word:\n"""\n${st.pinned}\n"""`;
  content += '\n\n[End of compressed context. Recent conversation follows.]';
  return { role: 'user', content };
}

function clip(text, keep) {
  const s = String(text || '');
  if (s.length <= keep) return s;
  return s.slice(0, keep).replace(/\s+\S*$/, '') || s.slice(0, keep);
}

function trimNote(length) {
  return `\n[… earlier tool result trimmed to save context: ${length.toLocaleString('en-US')} characters in all. Run the tool again if the rest is needed.]\n`;
}

/** A copy of a tool message with each long result cut to its first lines. */
function trimToolMessage(m) {
  if (!m || m.role !== 'tool') return m;
  const content = typeof m.content === 'string' ? m.content : '';
  if (content.length < TRIM_MIN_CHARS) return m;
  let changed = false;
  const short = (text) => {
    const s = String(text || '');
    if (s.length < TRIM_MIN_CHARS) return s;
    changed = true;
    return clip(s, TRIM_KEEP_CHARS) + trimNote(s.length);
  };
  let next;
  if (/<tool_response name="/.test(content)) {
    next = content.replace(/(<tool_response name="[^"]*">\n?)([\s\S]*?)(<\/tool_response>)/g, (_all, open, body, close) => open + short(body) + close);
  } else {
    next = short(content);
  }
  if (!changed) return m;
  const copy = { ...m, content: next };
  if (Array.isArray(m._tool_results)) {
    copy._tool_results = m._tool_results.map(r => (r && typeof r.output === 'string' ? { ...r, output: short(r.output) } : r));
  }
  return copy;
}

function buildView(messages, st) {
  if (!st.covered && !st.trimmed) return messages;
  const out = [];
  if (st.covered) out.push(summaryMessage(st));
  for (let i = st.covered; i < messages.length; i++) {
    out.push(i < st.trimmed ? trimToolMessage(messages[i]) : messages[i]);
  }
  return out;
}

/**
 * Where the tail that stays word for word begins: at least `keepTokens` and
 * KEEP_RECENT_TURNS messages from the end, never on a tool result. Returns
 * `floor` when nothing before the tail is left to compact.
 */
function tailStart(messages, floor, keepTokens) {
  let i = messages.length;
  let kept = 0;
  while (i > floor && (kept < keepTokens || messages.length - i < KEEP_RECENT_TURNS)) {
    i--;
    kept += messageTokens(messages[i]);
  }
  while (i > floor && messages[i].role === 'tool') i--;
  return i;
}

// ── Folding old messages into the summary ─────────────────────────────────────

function render(m) {
  const cap = (text) => {
    const s = String(text || '');
    if (s.length <= RENDER_MAX_CHARS) return s;
    const head = Math.floor(RENDER_MAX_CHARS * 0.7);
    const tail = RENDER_MAX_CHARS - head;
    return `${s.slice(0, head)}\n[… ${(s.length - RENDER_MAX_CHARS).toLocaleString('en-US')} characters left out …]\n${s.slice(-tail)}`;
  };
  const content = typeof m.content === 'string' ? m.content : JSON.stringify(m.content || '');
  let text = `[${m.role || 'unknown'}] ${cap(content)}`;
  if (Array.isArray(m.tool_calls)) {
    for (const tc of m.tool_calls) {
      const fn = (tc && tc.function) || {};
      const args = typeof fn.arguments === 'string' ? fn.arguments : JSON.stringify(fn.arguments || {});
      text += `\n  → called ${fn.name || 'tool'}(${args.length > 300 ? `${args.slice(0, 300)}…` : args})`;
    }
  }
  return text;
}

/** Split [from, to) into runs that fit one request; a run never begins with a tool result. */
function chunksOf(messages, from, to, chunkChars, trim) {
  const chunks = [];
  let texts = [];
  let size = 0;
  for (let i = from; i < to; i++) {
    const m = messages[i];
    if (texts.length && size >= chunkChars && m.role !== 'tool') {
      chunks.push({ text: texts.join('\n\n'), end: i });
      texts = [];
      size = 0;
    }
    const text = render(trim ? trimToolMessage(m) : m);
    texts.push(text);
    size += text.length + 2;
  }
  if (texts.length) chunks.push({ text: texts.join('\n\n'), end: to });
  return chunks;
}

const SUMMARIZER = [
  'You keep the working memory of an AI assistant during a long conversation with its user.',
  'You are given the summary so far (it may be empty) and the next part of the conversation.',
  'Write the updated summary that replaces both. The assistant will continue the work from your summary alone, so keep:',
  '- what the user wants: goals, exact requests, preferences, corrections and decisions;',
  '- facts learned: names, file paths, URLs, commands, numbers, identifiers and error messages, exact where they matter;',
  '- what was done and what came of it, including what failed and why;',
  '- what is still open, and the next step.',
  'Leave out pleasantries and repeated tool output. Do not invent anything. Keep what the earlier summary held unless the new part replaces it.',
  'Plain text under short headings, at most about 1,200 words. No remarks about the task itself.',
].join('\n');

async function summarize(previous, text, signal) {
  const { streamChat } = require('./ollama');
  const result = await streamChat({
    messages: [
      { role: 'system', content: SUMMARIZER },
      {
        role: 'user',
        content: `Summary so far:\n${previous ? previous : '(none yet)'}\n\nNext part of the conversation:\n\n${text}\n\nWrite the updated summary now.`,
      },
    ],
    maxTokens: SUMMARY_MAX_TOKENS,
    think: false,
    signal,
    onToken: () => {}, // Silent — no streaming to client
  });
  return (result && result.response ? String(result.response) : '').trim() || null;
}

/** The newest user message in [from, to) that says something; failing that, the newest. */
function lastUserText(messages, from, to) {
  let fallback = '';
  for (let i = to - 1; i >= from; i--) {
    const m = messages[i];
    if (m.role !== 'user' || typeof m.content !== 'string' || !m.content.trim()) continue;
    const s = m.content.trim();
    const text = s.length > PINNED_MAX_CHARS ? `${s.slice(0, PINNED_MAX_CHARS)} […]` : s;
    if (s.length >= 60) return text; // not an "ok" or a "go on"
    if (!fallback) fallback = text;
  }
  return fallback;
}

// ── Core ──────────────────────────────────────────────────────────────────────

async function run(sessionId, messages, activeDomainCount, opts) {
  const { force = false, signal, onEvent } = opts || {};
  const none = (view, reason) => ({ messages: view, compacted: false, reason });
  if (!Array.isArray(messages) || messages.length === 0) return none(messages, 'empty');

  let st = loadState(sessionId, messages);
  let view = buildView(messages, st);
  if (messages.length <= KEEP_RECENT_TURNS) return none(view, 'short');

  const cfg = settings();
  const { ctx, budget } = historyBudget(activeDomainCount);
  const threshold = budget * cfg.threshold;
  const before = estimateMessageTokens(view);
  if (!force && before <= threshold) return none(view, 'under');

  // Asked for by hand, a conversation smaller than the usual tail is still
  // worth compacting: keep a quarter of it.
  const keepTokens = Math.min(cfg.keepTokens, Math.floor(budget / 4), force ? Math.max(1500, Math.floor(before / 4)) : Infinity);
  const cut = tailStart(messages, st.covered, keepTokens);

  // Step 1: trim old tool results.
  let now = before;
  if (cfg.trim && cut > st.trimmed) {
    const trimmedState = { ...st, trimmed: cut };
    const trimmedView = buildView(messages, trimmedState);
    const after = estimateMessageTokens(trimmedView);
    if (after < now) {
      st = trimmedState;
      view = trimmedView;
      now = after;
      writeState(sessionId, st);
      console.log(`[compression] Session ${sessionId}: trimmed old tool results (${before} → ${after} tokens).`);
    }
    if (!force && now <= threshold) return none(view, 'trimmed');
  }

  // Step 2: fold everything before the tail into the summary.
  if (cut <= st.covered) return none(view, 'nothing-old');
  const chunkTokens = Math.max(1500, Math.min(CHUNK_MAX_TOKENS, Math.floor(ctx / 2) - SUMMARY_MAX_TOKENS));
  const chunks = chunksOf(messages, st.covered, cut, Math.floor(chunkTokens * charsPerToken), cfg.trim);
  // Too little to be worth a model call. By hand that only holds once there is
  // a summary: a second /compact right after the first has nothing to add.
  if ((!force || st.covered) && chunks.reduce((n, c) => n + c.text.length, 0) < 500 * charsPerToken) return none(view, force ? 'nothing-old' : 'too-little');

  console.log(`[compression] Session ${sessionId}: ${force ? `compacting on request at ${now} tokens` : `${now} tokens exceeds ${Math.round(threshold)} threshold`} (budget: ${budget}). Folding ${cut - st.covered} messages in ${chunks.length} part(s)...`);

  let summary = st.summary;
  let reached = st.covered;
  let failure = null;
  for (const chunk of chunks) {
    if (signal && signal.aborted) { failure = 'stopped'; break; }
    try {
      const next = await summarize(summary, chunk.text, signal);
      if (!next) { failure = 'the model returned no summary'; break; }
      summary = next;
      reached = chunk.end;
    } catch (err) {
      failure = err && err.message ? err.message : 'the summary request failed';
      break;
    }
  }
  if (failure) console.log(`[compression] ${failure}${reached > st.covered ? '; keeping the part already folded' : '. Returning uncompressed.'}`);
  if (reached <= st.covered) return { ...none(view, 'failed'), error: failure };

  const folded = reached - st.covered;
  st = {
    covered: reached,
    mark: fingerprint(messages[reached - 1]),
    summary,
    pinned: lastUserText(messages, 0, reached),
    trimmed: Math.max(st.trimmed, reached),
  };
  writeState(sessionId, st);
  view = buildView(messages, st);
  const after = estimateMessageTokens(view);
  console.log(`[compression] Compressed ${folded} messages (${before} → ${after} tokens, saved ${before - after})`);
  const event = { type: 'context_compacted', sessionId, summarized: folded, covered: reached, before, after, forced: !!force };
  if (typeof onEvent === 'function') {
    try { onEvent(event); } catch { /* a listener's problem */ }
  }
  return { messages: view, compacted: true, summarized: folded, covered: reached, before, after, ...(failure ? { error: failure } : {}) };
}

/**
 * The messages to send to the model: the session as it is while it fits, and
 * otherwise with old tool results trimmed and older turns folded into a summary.
 *
 * @param {string} sessionId - Session identifier
 * @param {Array} messages - Full message history (never modified)
 * @param {number} [activeDomainCount=0] - Number of active tool domains
 * @param {{signal?: AbortSignal, onEvent?: Function}} [opts]
 * @returns {Promise<Array>}
 */
async function compressIfNeeded(sessionId, messages, activeDomainCount = 0, opts = {}) {
  if (!messages) return messages;
  try {
    return (await run(sessionId, messages, activeDomainCount, { ...opts, force: false })).messages;
  } catch (err) {
    console.log(`[compression] Error: ${err.message}. Returning uncompressed.`);
    return messages;
  }
}

/**
 * Compact now, whatever the fill level (the /compact command).
 * @returns {Promise<{ok: boolean, message: string, before?: number, after?: number, summarized?: number}>}
 */
async function compactNow(sessionId, messages, activeDomainCount = 0, opts = {}) {
  try {
    const result = await run(sessionId, messages, activeDomainCount, { ...opts, force: true });
    if (result.compacted) {
      return {
        ok: true,
        before: result.before,
        after: result.after,
        summarized: result.summarized,
        message: `Summarized ${result.summarized} earlier message${result.summarized === 1 ? '' : 's'}: about ${result.before.toLocaleString('en-US')} → ${result.after.toLocaleString('en-US')} tokens of conversation. The full transcript is kept.`,
      };
    }
    const why = {
      empty: 'There is no conversation to compact yet.',
      short: 'The conversation is too short to compact.',
      'nothing-old': 'Everything here is recent; there is nothing older to summarize yet.',
      failed: `The summary could not be written (${result.error || 'no answer from the model'}). Nothing was changed.`,
    }[result.reason] || 'Nothing to compact.';
    return { ok: false, message: why };
  } catch (err) {
    return { ok: false, message: `Compaction failed: ${err.message}` };
  }
}

/** compactNow for a stored session, by id. */
async function compactSession(sessionId, opts = {}) {
  const { getSessionMessages } = require('./sessions');
  return compactNow(sessionId, getSessionMessages(sessionId), 0, opts);
}

module.exports = {
  compressIfNeeded,
  compactNow,
  compactSession,
  forget,
  estimateTokens,
  estimateMessageTokens,
  calibrate,
  settings,
  COMPRESSION_THRESHOLD,
  KEEP_RECENT_TURNS,
  KEEP_RECENT_TOKENS,
  SYSTEM_PROMPT_TOKENS,
  OUTPUT_RESERVE,
  CORE_TOOL_TOKENS,
  TOOL_TOKENS_PER_DOMAIN,
  // for tests
  _trimToolMessage: trimToolMessage,
  _tailStart: tailStart,
  _stateFile: stateFile,
  _reset() { _states.clear(); },
};
