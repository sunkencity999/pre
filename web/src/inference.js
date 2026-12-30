'use strict';

// Transport, location and billing are independent. A local gateway can still
// forward to a paid service. No address here changes authentication or routing.
function traits(p) {
  const native = ['ollama','llamacpp','tinygrad'].includes(p.type);
  let host = '';
  try { host = new URL(p.base_url).hostname; } catch {}
  const local = native || (p.type === 'openai' && !!host && require('./context-window').isLocalHost(host));
  const metered = typeof p.metered === 'boolean' ? p.metered : !local;
  const restricted = /^(o[134]|gpt-5)(?:[.\-]|$)/i.test(p.model || '');
  const sampling = p.sampling !== false && (native || (['openai','azure'].includes(p.type) && !restricted));
  const effort = p.reasoning_effort === true || (host === 'api.openai.com' && /^(o3|o4-mini|gpt-5)(-|$)/i.test(p.model || ''));
  return {local, metered, sampling, effort, completionTokens: restricted || p.type === 'azure'};
}

function outputLimit(p, requested = 65536, room = Infinity) {
  const limit = Number(p.max_tokens);
  const cap = Number.isSafeInteger(limit) && limit > 0 ? limit : traits(p).metered ? 4096 : 65536;
  if (room < 1) throw new Error('No output space left in this context. Shorten the input or start a new conversation.');
  return Math.min(requested, cap, Math.floor(room));
}

// Deliberately exclude Ollama-only options, roles, URLs, tools and budgets.
function chatOptions(p, options = {}, effort) {
  const support = traits(p), out = {};
  if (support.sampling) {
    for (const [name, max] of [['temperature', 2], ['top_p', 1]]) {
      const v = options?.[name];
      if (Number.isFinite(v) && v >= 0 && v <= max) out[name] = v;
    }
  }
  if (support.effort && ['low','medium','high'].includes(effort)) out.reasoning_effort = effort;
  return out;
}

module.exports = {traits, outputLimit, chatOptions};
