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

// One negotiated control at a time. Never merge model metadata or arbitrary
// option objects into a request. Budget and template fields are local extensions.
function reasoningOptions(provider, option) {
  if (!option || !['openai','azure','llamacpp'].includes(provider.type)) return {};
  const {kind, value} = option;
  if (kind === 'effort' && ['low','medium','high','none'].includes(value))
    return {reasoning_effort:value};
  if (!traits(provider).local) return {};
  if (kind === 'template' && typeof value === 'boolean')
    return {chat_template_kwargs:{enable_thinking:value}};
  if (kind === 'budget' && Number.isSafeInteger(value) && value >= 0 && value <= 65536)
    return {reasoning_budget_tokens:value};
  return {};
}

function rejectedControl(body, message) {
  const mentions = key => Object.hasOwn(body,key) && new RegExp('\\b'+key+'\\b','i').test(message);
  if (['reasoning_budget_tokens','chat_template_kwargs','reasoning_effort'].some(mentions) ||
      (body.chat_template_kwargs && /\benable_thinking\b/i.test(message))) return 'reasoning';
  if (mentions('temperature') || mentions('top_p')) return 'sampling';
  return null;
}
module.exports.reasoningOptions = reasoningOptions;
module.exports.rejectedControl = rejectedControl;
