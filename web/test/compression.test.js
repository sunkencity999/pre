// Tests for Session Compression (compression.js)

jest.mock('../src/constants', () => {
  const path = require('path');
  const os = require('os');
  const fs = require('fs');
  const PRE_DIR = path.join(os.tmpdir(), '.pre-test-compression-' + process.pid);
  fs.mkdirSync(PRE_DIR, { recursive: true });
  fs.mkdirSync(path.join(PRE_DIR, 'sessions'), { recursive: true });
  fs.mkdirSync(path.join(PRE_DIR, 'memory'), { recursive: true });
  fs.mkdirSync(path.join(PRE_DIR, 'artifacts'), { recursive: true });
  return {
    PRE_DIR,
    MODEL: 'test-model',
    MODEL_CTX: 131072,  // Standard context window
    OLLAMA_PORT: 11434,
    MAX_TOOL_TURNS: 35,
    SESSIONS_DIR: path.join(PRE_DIR, 'sessions'),
    MEMORY_DIR: path.join(PRE_DIR, 'memory'),
    ARTIFACTS_DIR: path.join(PRE_DIR, 'artifacts'),
    CONNECTIONS_FILE: path.join(PRE_DIR, 'connections.json'),
    COMFYUI_FILE: path.join(PRE_DIR, 'comfyui.json'),
    CRON_FILE: path.join(PRE_DIR, 'cron.json'),
    RESEARCH_AGENT_MAX_TURNS: 30,
    RESEARCH_MAX_SECTIONS: 8,
    RESEARCH_MAX_SOURCES: 5,
  };
});
jest.mock('../src/ollama', () => ({
  streamChat: jest.fn().mockResolvedValue({ response: 'Compressed summary of conversation.' }),
}));

describe('compression — token estimation', () => {
  const compression = require('../src/compression');

  test('estimateTokens returns positive number for text', () => {
    const tokens = compression.estimateTokens('hello world');
    expect(tokens).toBeGreaterThan(0);
    expect(typeof tokens).toBe('number');
  });

  test('estimateTokens returns 0 for null/empty', () => {
    expect(compression.estimateTokens(null)).toBe(0);
    expect(compression.estimateTokens('')).toBe(0);
    expect(compression.estimateTokens(undefined)).toBe(0);
  });

  test('estimateTokens scales with text length', () => {
    const short = compression.estimateTokens('hello');
    const long = compression.estimateTokens('hello '.repeat(100));
    expect(long).toBeGreaterThan(short);
  });

  test('estimateMessageTokens handles message array', () => {
    const messages = [
      { role: 'user', content: 'Hello, how are you?' },
      { role: 'assistant', content: 'I am fine, thank you!' },
    ];
    const tokens = compression.estimateMessageTokens(messages);
    expect(tokens).toBeGreaterThan(0);
  });

  test('estimateMessageTokens accounts for tool_calls', () => {
    const withoutTools = [{ role: 'assistant', content: 'hello' }];
    const withTools = [{
      role: 'assistant',
      content: 'hello',
      tool_calls: [{ function: { name: 'bash', arguments: { command: 'echo test' } } }],
    }];
    const tokensWithout = compression.estimateMessageTokens(withoutTools);
    const tokensWith = compression.estimateMessageTokens(withTools);
    expect(tokensWith).toBeGreaterThan(tokensWithout);
  });

  test('estimateMessageTokens accounts for thinking', () => {
    const withoutThinking = [{ role: 'assistant', content: 'hello' }];
    const withThinking = [{
      role: 'assistant',
      content: 'hello',
      thinking: 'Let me think about this carefully...',
    }];
    const tokensWithout = compression.estimateMessageTokens(withoutThinking);
    const tokensWith = compression.estimateMessageTokens(withThinking);
    expect(tokensWith).toBeGreaterThan(tokensWithout);
  });
});

describe('compression — budget constants', () => {
  const compression = require('../src/compression');

  test('exports expected constants', () => {
    expect(compression.COMPRESSION_THRESHOLD).toBeGreaterThan(0);
    expect(compression.COMPRESSION_THRESHOLD).toBeLessThan(1);
    expect(compression.KEEP_RECENT_TURNS).toBeGreaterThanOrEqual(4);
    expect(compression.SYSTEM_PROMPT_TOKENS).toBeGreaterThan(0);
    expect(compression.OUTPUT_RESERVE).toBeGreaterThan(0);
    expect(compression.CORE_TOOL_TOKENS).toBeGreaterThan(0);
    expect(compression.TOOL_TOKENS_PER_DOMAIN).toBeGreaterThan(0);
  });
});

describe('compression — compressIfNeeded', () => {
  const compression = require('../src/compression');

  test('returns messages unchanged if under threshold', async () => {
    const messages = [
      { role: 'user', content: 'Hello' },
      { role: 'assistant', content: 'Hi there' },
    ];
    const result = await compression.compressIfNeeded('test-session', messages, 0);
    expect(result).toEqual(messages);
  });

  test('returns messages unchanged if too few messages', async () => {
    const messages = [
      { role: 'user', content: 'test' },
    ];
    const result = await compression.compressIfNeeded('test-short', messages, 0);
    expect(result).toEqual(messages);
  });

  test('compresses when over threshold', async () => {
    // Create a large message set that would exceed the budget
    const messages = [];
    for (let i = 0; i < 100; i++) {
      messages.push({
        role: i % 2 === 0 ? 'user' : 'assistant',
        content: 'A'.repeat(5000), // ~1400 tokens each, 100 messages = ~140K tokens
      });
    }
    const result = await compression.compressIfNeeded('test-compress', messages, 0);
    // Should have fewer messages than original
    expect(result.length).toBeLessThan(messages.length);
    // First message should be compressed context
    expect(result[0].content).toContain('[Compressed conversation context');
    // Recent messages preserved
    expect(result.length).toBeGreaterThanOrEqual(compression.KEEP_RECENT_TURNS + 1);
  });

  test('preserves recent turns during compression', async () => {
    const messages = [];
    for (let i = 0; i < 100; i++) {
      messages.push({
        role: i % 2 === 0 ? 'user' : 'assistant',
        content: `Message ${i}: ${'A'.repeat(5000)}`,
      });
    }
    const result = await compression.compressIfNeeded('test-preserve', messages, 0);
    // Last KEEP_RECENT_TURNS messages should be preserved
    const lastOriginal = messages.slice(-compression.KEEP_RECENT_TURNS);
    const lastResult = result.slice(-compression.KEEP_RECENT_TURNS);
    for (let i = 0; i < lastOriginal.length; i++) {
      expect(lastResult[i].content).toBe(lastOriginal[i].content);
    }
  });
});

describe('compression — compaction that keeps what it read', () => {
  const fs = require('fs');
  const compression = require('../src/compression');
  const { streamChat } = require('../src/ollama');

  // 100 alternating messages, each with a marker no other message has.
  const talk = (n = 100, size = 5000) => Array.from({ length: n }, (_, i) => ({
    role: i % 2 === 0 ? 'user' : 'assistant',
    content: `MARK-${i}- ${'A'.repeat(size)}`,
  }));
  // Rounds of: a request, a tool call, a large tool result.
  const toolWork = (rounds = 30, size = 20000) => {
    const out = [];
    for (let i = 0; i < rounds; i++) {
      out.push({ role: 'user', content: `request ${i}` });
      out.push({ role: 'assistant', content: '', tool_calls: [{ id: `c${i}`, function: { name: 'read_file', arguments: { path: `/f${i}` } } }] });
      out.push({
        role: 'tool',
        content: `<tool_response name="read_file">\nRESULT-${i}- ${'B'.repeat(size)}</tool_response>`,
        _tool_results: [{ name: 'read_file', output: `RESULT-${i}- ${'B'.repeat(size)}`, tool_call_id: `c${i}` }],
      });
    }
    return out;
  };
  const prompts = () => streamChat.mock.calls.map(c => c[0].messages[1].content).join('\n');

  beforeEach(() => {
    streamChat.mockClear();
    streamChat.mockResolvedValue({ response: 'Compressed summary of conversation.' });
    delete process.env.PRE_COMPACT_THRESHOLD;
    delete process.env.PRE_COMPACT_KEEP_TOKENS;
    delete process.env.PRE_COMPACT_TRIM;
  });

  test('the summarizer is shown every old message, not the first few', async () => {
    const messages = talk();
    const result = await compression.compressIfNeeded('all-read', messages, 0);
    const kept = result.length - 1;
    const old = messages.length - kept;
    expect(old).toBeGreaterThan(50);
    const seen = prompts();
    for (let i = 0; i < old; i++) expect(seen).toContain(`MARK-${i}-`);
    // ...and nothing from the tail, which stays word for word
    expect(seen).not.toContain(`MARK-${old}-`);
    expect(result.slice(1)).toEqual(messages.slice(old));
  });

  test('a long history is folded in parts, each given the summary so far', async () => {
    let n = 0;
    streamChat.mockImplementation(async () => ({ response: `summary v${++n}` }));
    const result = await compression.compressIfNeeded('in-parts', talk(), 0);
    expect(streamChat.mock.calls.length).toBeGreaterThan(1);
    expect(streamChat.mock.calls[0][0].messages[1].content).toContain('(none yet)');
    expect(streamChat.mock.calls[1][0].messages[1].content).toContain('summary v1');
    expect(result[0].content).toContain(`summary v${n}`);
  });

  test('the summary is saved: the next turn does not summarize again', async () => {
    const messages = talk();
    const first = await compression.compressIfNeeded('saved', messages, 0);
    const calls = streamChat.mock.calls.length;
    expect(calls).toBeGreaterThan(0);
    expect(fs.existsSync(compression._stateFile('saved'))).toBe(true);

    const again = await compression.compressIfNeeded('saved', messages, 0);
    expect(streamChat.mock.calls.length).toBe(calls);
    expect(again).toEqual(first);

    // New messages join the tail; the summary stands
    const longer = [...messages, { role: 'user', content: 'and then?' }, { role: 'assistant', content: 'this.' }];
    const third = await compression.compressIfNeeded('saved', longer, 0);
    expect(streamChat.mock.calls.length).toBe(calls);
    expect(third[0]).toEqual(first[0]);
    expect(third.slice(-2)).toEqual(longer.slice(-2));

    // ...also after a restart
    compression._reset();
    const reloaded = await compression.compressIfNeeded('saved', longer, 0);
    expect(streamChat.mock.calls.length).toBe(calls);
    expect(reloaded).toEqual(third);
  });

  test('a later compaction folds only what was added since', async () => {
    const messages = talk();
    await compression.compressIfNeeded('grows', messages, 0);
    streamChat.mockClear();
    streamChat.mockResolvedValue({ response: 'second summary' });
    const longer = [...messages, ...talk(60).map((m, i) => ({ ...m, content: `NEW-${i}- ${'C'.repeat(5000)}` }))];
    const result = await compression.compressIfNeeded('grows', longer, 0);
    expect(streamChat).toHaveBeenCalled();
    const seen = prompts();
    expect(seen).toContain('Compressed summary of conversation.'); // the summary so far
    expect(seen).not.toContain('MARK-0-');                          // not the messages behind it
    expect(seen).toContain('NEW-0-');
    expect(result[0].content).toContain('second summary');
  });

  test('a rewound session drops a summary that no longer fits', async () => {
    const messages = talk();
    await compression.compressIfNeeded('rewound', messages, 0);
    const short = messages.slice(0, 10);
    const result = await compression.compressIfNeeded('rewound', short, 0);
    expect(result).toEqual(short);
    expect(fs.existsSync(compression._stateFile('rewound'))).toBe(false);
  });

  test('the last request before the tail is carried word for word', async () => {
    const messages = [{ role: 'user', content: 'Build the quarterly report from /data/q3.csv' }, ...toolWork(30).slice(1)];
    process.env.PRE_COMPACT_TRIM = '0';
    const result = await compression.compressIfNeeded('pinned', messages, 0);
    expect(result[0].content).toContain('[Compressed conversation context');
    const tailHasUser = result.slice(1).some(m => m.role === 'user');
    expect(tailHasUser || result[0].content.includes('request ')).toBe(true);
    expect(result[0].content).toMatch(/word for word:\n"""\n(request \d+|Build the quarterly report)/);
  });

  test('old tool results are trimmed first, without asking the model', async () => {
    const messages = toolWork();
    const copy = JSON.parse(JSON.stringify(messages));
    const result = await compression.compressIfNeeded('trim', messages, 0);
    expect(streamChat).not.toHaveBeenCalled();
    expect(result.length).toBe(messages.length);
    expect(messages).toEqual(copy); // the session itself is untouched
    expect(result[2].content).toContain('RESULT-0-');
    expect(result[2].content).toContain('trimmed to save context');
    expect(result[2].content.length).toBeLessThan(1000);
    expect(result[2].content).toMatch(/^<tool_response name="read_file">\n[\s\S]*<\/tool_response>$/);
    expect(result[2]._tool_results[0].output.length).toBeLessThan(1000);
    expect(result[2]._tool_results[0].tool_call_id).toBe('c0');
    // the newest result is whole
    expect(result[result.length - 1]).toBe(messages[messages.length - 1]);
    expect(compression.estimateMessageTokens(result)).toBeLessThan(compression.estimateMessageTokens(messages) / 2);
  });

  test('trimming can be switched off', async () => {
    process.env.PRE_COMPACT_TRIM = '0';
    const result = await compression.compressIfNeeded('no-trim', toolWork(), 0);
    expect(streamChat).toHaveBeenCalled();
    expect(result[0].content).toContain('[Compressed conversation context');
    expect(result.slice(1).every(m => !String(m.content).includes('trimmed to save context'))).toBe(true);
  });

  test('the tail never starts on a tool result', () => {
    const messages = toolWork(10, 3000);
    for (const keep of [500, 1000, 2000, 5000]) {
      const cut = compression._tailStart(messages, 0, keep);
      expect(messages[cut].role).not.toBe('tool');
      expect(messages.length - cut).toBeGreaterThanOrEqual(compression.KEEP_RECENT_TURNS);
    }
  });

  test('a summary that fails leaves the conversation as it was', async () => {
    streamChat.mockResolvedValue({ response: '' });
    const messages = talk();
    const result = await compression.compressIfNeeded('fails', messages, 0);
    expect(result).toEqual(messages);
    streamChat.mockRejectedValue(new Error('model unreachable'));
    expect(await compression.compressIfNeeded('fails', messages, 0)).toEqual(messages);
  });

  test('when a later part fails, the parts already folded are kept', async () => {
    streamChat.mockResolvedValueOnce({ response: 'part one' }).mockRejectedValue(new Error('gone'));
    const messages = talk();
    const result = await compression.compressIfNeeded('partial', messages, 0);
    expect(result[0].content).toContain('part one');
    expect(result.length).toBeGreaterThan(18); // more than the tail: the unfolded middle is still there
    expect(result.length).toBeLessThan(messages.length);
    expect(result[1].role).not.toBe('tool');
  });

  test('the threshold is a setting', async () => {
    const messages = talk(40); // ~57K tokens: under the default threshold
    expect(await compression.compressIfNeeded('setting', messages, 0)).toEqual(messages);
    expect(streamChat).not.toHaveBeenCalled();
    process.env.PRE_COMPACT_THRESHOLD = '0.3';
    const result = await compression.compressIfNeeded('setting', messages, 0);
    expect(result[0].content).toContain('[Compressed conversation context');
    expect(compression.settings().threshold).toBe(0.3);
    process.env.PRE_COMPACT_THRESHOLD = '50';
    expect(compression.settings().threshold).toBe(0.5);
    process.env.PRE_COMPACT_THRESHOLD = 'nonsense';
    expect(compression.settings().threshold).toBe(compression.COMPRESSION_THRESHOLD);
  });

  test('compactNow compacts below the threshold and says what it did', async () => {
    const messages = talk(40);
    const done = await compression.compactNow('manual', messages, 0);
    expect(done.ok).toBe(true);
    expect(done.summarized).toBeGreaterThan(0);
    expect(done.after).toBeLessThan(done.before);
    expect(done.message).toMatch(/Summarized \d+ earlier messages/);
    const view = await compression.compressIfNeeded('manual', messages, 0);
    expect(view[0].content).toContain('[Compressed conversation context');

    // asked again at once, there is nothing to add
    streamChat.mockClear();
    const again = await compression.compactNow('manual', messages, 0);
    expect(again.ok).toBe(false);
    expect(again.message).toMatch(/nothing older/);
    expect(streamChat).not.toHaveBeenCalled();

    // a conversation smaller than the usual tail is compacted too, when asked
    const small = await compression.compactNow('manual-small', talk(24, 1500), 0);
    expect(small.ok).toBe(true);
    expect(small.summarized).toBeGreaterThan(6);

    const nothing = await compression.compactNow('manual-short', talk(4), 0);
    expect(nothing.ok).toBe(false);
    expect(nothing.message).toMatch(/too short/);
  });

  test('the client is told once when a summary is made', async () => {
    const events = [];
    const messages = talk();
    await compression.compressIfNeeded('told', messages, 0, { onEvent: e => events.push(e) });
    await compression.compressIfNeeded('told', messages, 0, { onEvent: e => events.push(e) });
    expect(events.length).toBe(1);
    expect(events[0]).toMatchObject({ type: 'context_compacted', sessionId: 'told', forced: false });
    expect(events[0].after).toBeLessThan(events[0].before);
  });

  test('forget removes what was saved', async () => {
    await compression.compressIfNeeded('gone', talk(), 0);
    expect(fs.existsSync(compression._stateFile('gone'))).toBe(true);
    compression.forget('gone');
    expect(fs.existsSync(compression._stateFile('gone'))).toBe(false);
  });
});
