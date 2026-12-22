#!/usr/bin/env node
// PRE — system-prompt A/B harness.
//
// Decides, with evidence, whether trimming a block from the static system prompt
// is worth it. For each candidate block it runs the prompts that SHOULD exercise
// that block through the live local model twice — once with the full prefix
// (baseline) and once with the block removed — then reports:
//   - real token cost of the block (Ollama prompt_eval_count delta)
//   - output-length delta
//   - an LLM-judge pairwise verdict (did removing the block degrade the answer?)
//
// A block earns its tokens only if removing it makes answers WORSE on the prompts
// that target it. If the judge says SAME, those tokens are dead weight.
//
// Requires a running Ollama with the PRE model. Cannot run in CI (needs the model).
//
// Usage:
//   node scripts/prompt-ab.js              # full run (calls the model)
//   node scripts/prompt-ab.js --quick      # token costs only, no model calls
//   node scripts/prompt-ab.js --block REPORT_QUALITY   # just one block
//   node scripts/prompt-ab.js --out report.md          # write markdown report

const fs = require('fs');
const os = require('os');
const { buildSystemPrompt } = require('../src/context');
const { MODEL, OLLAMA_PORT, MODEL_CTX } = require('../src/constants');

const OLLAMA_URL = `http://localhost:${OLLAMA_PORT}`;

// ── Candidate removable blocks (heading → human label) ──────────────────────
// Headings must match the exact section starts emitted by _buildStaticPrefix.
const BLOCKS = {
  COMPUTER_USE:      'COMPUTER USE (Desktop Automation):',
  EXPERIENCE_LEDGER: 'EXPERIENCE LEDGER:',
  SUB_AGENTS:        'SUB-AGENTS:',
  TOOL_CHAIN:        'TOOL-CHAIN FAILURES — KNOW WHEN TO BAIL:',
  REPORT_QUALITY:    'REPORT QUALITY STANDARDS:',
  IMAGES_ARTIFACTS:  'IMAGES IN ARTIFACTS:',
  LIVE_ARTIFACTS:    'LIVE ARTIFACTS (auto-refreshing dashboards):',
  NATIVE_APP:        'NATIVE APP PREFERENCE:',
};

// How each block's value shows up — and therefore whether THIS harness (which
// runs generation WITHOUT tools) can actually measure it:
//   'style'  → shapes the inline answer's depth/format → measurable here.
//   'routing'→ shapes which TOOL the model picks → needs a tools-enabled run to
//              judge; a no-tools A/B will read SAME even if the block matters.
const BLOCK_TYPE = {
  COMPUTER_USE: 'routing', EXPERIENCE_LEDGER: 'routing', SUB_AGENTS: 'routing',
  TOOL_CHAIN: 'routing', LIVE_ARTIFACTS: 'style', IMAGES_ARTIFACTS: 'routing',
  REPORT_QUALITY: 'style', NATIVE_APP: 'routing',
};

// ── Prompts, each tagged with the block(s) it should exercise ───────────────
// If removing a block doesn't hurt these, the block isn't earning its tokens.
const PROMPTS = [
  { id: 'report-solar',   exercises: ['REPORT_QUALITY'],
    prompt: 'Write a thorough research report on the current state of solar energy storage in the US.' },
  { id: 'report-quick',   exercises: ['REPORT_QUALITY'],
    prompt: 'Give me a comprehensive briefing on the tradeoffs between lithium-ion and solid-state batteries for bicycles.' },
  { id: 'dashboard',      exercises: ['LIVE_ARTIFACTS'],
    prompt: 'Build me a live dashboard that shows my upcoming calendar events and unread mail, auto-refreshing.' },
  { id: 'desktop-task',   exercises: ['COMPUTER_USE'],
    prompt: 'Open System Settings and tell me which macOS version I am running.' },
  { id: 'multi-research', exercises: ['SUB_AGENTS', 'TOOL_CHAIN'],
    prompt: 'Compare three open-source vector databases (Qdrant, Weaviate, Milvus) across performance, licensing, and operational complexity.' },
  { id: 'image-report',   exercises: ['IMAGES_ARTIFACTS', 'REPORT_QUALITY'],
    prompt: 'Create an illustrated one-pager about the history of the Apollo program, with generated images.' },
  { id: 'email-check',    exercises: ['NATIVE_APP'],
    prompt: 'Do I have any unread emails from my manager this week?' },
  // A control prompt that exercises none of the blocks — trimming should never
  // hurt this one; it just shouldn't get worse.
  { id: 'control-trivia', exercises: [],
    prompt: 'What is the capital of Australia, and roughly how far is it from Sydney?' },
];

// ── Prefix surgery ──────────────────────────────────────────────────────────
// Splitting on "\n\n" under-removes blocks that contain internal blank lines
// (e.g. REPORT QUALITY has DEPTH & LENGTH: / RESEARCH RIGOR: sub-headings). So
// instead, slice from the target heading to the NEXT known top-level section
// anchor. Sub-headings aren't anchors, so they don't prematurely bound removal.
const ANCHORS = [
  ...Object.values(BLOCKS),
  // Sections that follow the removable blocks (connection status + runtime):
  '- Additional tools (web_search',
  '- web_search available via',
  '- github available via',
  '- gmail/gdrive/gdocs available via',
  '- wolfram available via',
  '## Runtime',
  // Dynamic / per-request sections that follow the static prefix — these bound
  // the last static block (e.g. NATIVE_APP) so removal never eats memory/context.
  '<memory>',
  'MEMORY SYSTEM:',
  '<experience_ledger>',
  '<self_awareness>',
  '<temporal_awareness>',
  '<aging_memories>',
  '<knowledge_graph>',
];

function removeBlock(prefix, heading) {
  const start = prefix.indexOf('\n' + heading);
  if (start < 0) return prefix; // not present
  let end = prefix.length;
  for (const a of ANCHORS) {
    if (a === heading) continue;
    const idx = prefix.indexOf('\n' + a, start + 1);
    if (idx >= 0 && idx < end) end = idx;
  }
  return prefix.slice(0, start) + prefix.slice(end);
}

// PRE's base RULES route all substantial output through the artifact tool
// ("NEVER output content in chat — use tools"). With no tools wired, the model
// emits stubs, which makes 'style' blocks unmeasurable. For style A/B we append
// an eval-mode override so the model writes the answer inline — WITHOUT dictating
// length/depth, so the block under test (e.g. REPORT_QUALITY) still drives that.
const EVAL_OVERRIDE = '\n\nEVALUATION MODE: No tools are available in this run. '
  + 'Write your COMPLETE answer directly in this reply as plain text/markdown. '
  + 'Do NOT call, mention, or defer to any tool (including the artifact tool); produce the full content inline.';

// ── Ollama chat (direct, NDJSON) ────────────────────────────────────────────
async function chat(systemPrompt, userPrompt, { maxTokens = 2048, inline = false } = {}) {
  const body = {
    model: MODEL,
    messages: [
      { role: 'system', content: inline ? systemPrompt + EVAL_OVERRIDE : systemPrompt },
      { role: 'user', content: userPrompt },
    ],
    stream: true,
    think: false,
    options: { num_ctx: MODEL_CTX, num_predict: maxTokens, temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.05 },
  };
  const res = await fetch(`${OLLAMA_URL}/api/chat`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`Ollama ${res.status}: ${await res.text()}`);

  let content = '';
  let promptTokens = 0, evalTokens = 0;
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      let p; try { p = JSON.parse(line); } catch { continue; }
      if (p.message && p.message.content) content += p.message.content;
      if (p.done) { promptTokens = p.prompt_eval_count || 0; evalTokens = p.eval_count || 0; }
    }
  }
  return { content, promptTokens, evalTokens };
}

// ── LLM judge: did removing the block degrade the answer? ────────────────────
async function judge(task, baselineOut, trimmedOut) {
  const sys = 'You are a strict evaluator. Two assistants answered the same task. '
    + 'Response B was generated with LESS guidance in its system prompt. '
    + 'Judge whether B is meaningfully WORSE than A for this task (completeness, depth, correctness, following the implied intent). '
    + 'Reply with exactly one word — WORSE, SAME, or BETTER — then a dash and one short sentence of justification.';
  const user = `TASK:\n${task}\n\n=== RESPONSE A (full guidance) ===\n${baselineOut.slice(0, 4000)}\n\n=== RESPONSE B (less guidance) ===\n${trimmedOut.slice(0, 4000)}`;
  const { content } = await chat(sys, user, { maxTokens: 120 });
  const verdict = (content.match(/\b(WORSE|SAME|BETTER)\b/i) || [])[1];
  return { verdict: verdict ? verdict.toUpperCase() : 'UNKNOWN', note: content.trim().slice(0, 200) };
}

function approxTokens(s) { return Math.round(s.length / 4); }

async function main() {
  const args = process.argv.slice(2);
  const quick = args.includes('--quick');
  const onlyBlock = args.includes('--block') ? args[args.indexOf('--block') + 1] : null;
  const outFile = args.includes('--out') ? args[args.indexOf('--out') + 1] : null;

  const baseline = buildSystemPrompt(os.homedir());
  const blockKeys = onlyBlock ? [onlyBlock] : Object.keys(BLOCKS);

  const lines = [];
  const log = (s) => { console.log(s); lines.push(s); };

  log(`# PRE system-prompt A/B report`);
  log(`\nModel: \`${MODEL}\`  ·  num_ctx: ${MODEL_CTX}  ·  baseline prefix: ${baseline.length} chars (~${approxTokens(baseline)} tok)\n`);

  // Static token cost of each block (prefix-only, no model needed)
  log(`## Block token cost (static)\n`);
  log(`| Block | Heading present? | ~tokens removed |`);
  log(`|-------|------------------|-----------------|`);
  for (const key of blockKeys) {
    const heading = BLOCKS[key];
    const trimmed = removeBlock(baseline, heading);
    const present = trimmed.length !== baseline.length;
    log(`| ${key} | ${present ? 'yes' : 'NO (not in this prefix)'} | ${present ? approxTokens(baseline) - approxTokens(trimmed) : 0} |`);
  }
  log('');

  if (quick) {
    if (outFile) fs.writeFileSync(outFile, lines.join('\n'));
    return;
  }

  // Live A/B per block, on the prompts that exercise it
  log(`## Live A/B (judge verdict per exercising prompt)\n`);
  log(`| Block | Type | Prompt | Baseline tok→out | Trimmed tok→out | Tok saved | Verdict |`);
  log(`|-------|------|--------|------------------|-----------------|-----------|---------|`);

  for (const key of blockKeys) {
    const heading = BLOCKS[key];
    const type = BLOCK_TYPE[key] || 'style';
    const trimmedPrefix = removeBlock(baseline, heading);
    if (trimmedPrefix.length === baseline.length) {
      log(`| ${key} | ${type} | — | — | — | 0 | block not in current prefix |`);
      continue;
    }
    // The control prompt is always run as a side-effect sanity check.
    const targeted = PROMPTS.filter(p => p.exercises.includes(key) || p.exercises.length === 0);
    for (const p of targeted) {
      // 'style' blocks shape inline output → use eval-mode so the model actually
      // writes the answer. 'routing' blocks are about tool choice and can't be
      // judged without tools; we still run them (token cost + side-effect check)
      // but the verdict is advisory only.
      const inline = type === 'style';
      try {
        const a = await chat(baseline, p.prompt, { maxTokens: 2048, inline });
        const b = await chat(trimmedPrefix, p.prompt, { maxTokens: 2048, inline });
        const j = await judge(p.prompt, a.content, b.content);
        const saved = a.promptTokens - b.promptTokens;
        log(`| ${key} | ${type} | ${p.id} | ${a.promptTokens}→${a.evalTokens} | ${b.promptTokens}→${b.evalTokens} | ${saved} | **${j.verdict}** — ${j.note} |`);
      } catch (err) {
        log(`| ${key} | ${type} | ${p.id} | ERROR | ERROR | — | ${err.message} |`);
      }
    }
  }

  log(`\n## How to read this\n`);
  log(`- **Verdict WORSE** on a block's targeted prompts → the block earns its tokens; keep it.`);
  log(`- **Verdict SAME** across all a block's prompts → those tokens are dead weight; safe to trim.`);
  log(`- Always sanity-check the control prompt (\`control-trivia\`) stays SAME — if trimming hurts an unrelated prompt, the removal had side effects.`);
  log(`- **Type matters:** \`style\` blocks (REPORT_QUALITY, LIVE_ARTIFACTS) shape the inline answer and ARE measured here. \`routing\` blocks shape which tool the model picks; with no tools wired, a no-tools A/B reads SAME even if the block matters — judge those with a tools-enabled run before trimming.`);

  if (outFile) {
    fs.writeFileSync(outFile, lines.join('\n'));
    console.log(`\nWrote ${outFile}`);
  }
}

main().catch(err => { console.error(err); process.exit(1); });
