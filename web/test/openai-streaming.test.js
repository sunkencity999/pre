// Tests for OpenAI-compatible SSE streaming in src/ollama.js

// Mock connections to control provider config
let mockProvider = { type: 'ollama' };
jest.mock('../src/connections', () => ({
  getProvider: () => mockProvider,
  loadConnections: () => ({}),
}));
jest.mock('../src/constants', () => ({
  MODEL: 'pre-gemma4',
  MODEL_CTX: 8192,
  OLLAMA_PORT: 11434,
  CONNECTIONS_FILE: '/tmp/test-connections.json',
}));

const { safeParseJSON } = require('../src/ollama');

describe('OpenAI streaming support', () => {
  beforeEach(() => {
    mockProvider = { type: 'ollama' };
  });

  describe('safeParseJSON', () => {
    test('parses valid JSON', () => {
      expect(safeParseJSON('{"name":"test"}')).toEqual({ name: 'test' });
    });

    test('repairs literal newlines in strings', () => {
      const result = safeParseJSON('{"text":"line1\nline2"}');
      expect(result).toEqual({ text: 'line1\nline2' });
    });

    test('returns null for unparseable input', () => {
      expect(safeParseJSON('not json at all')).toBeNull();
    });
  });

  describe('SSE tool call argument accumulation', () => {
    // Simulates the fragment accumulation pattern from _streamChatOpenAI
    test('accumulates fragments into complete arguments', () => {
      const toolCallAccum = new Map();

      // Simulate 3 SSE chunks with tool call fragments
      const chunks = [
        { index: 0, function: { name: 'read_file', arguments: '{"pat' } },
        { index: 0, function: { arguments: 'h":"/tmp' } },
        { index: 0, function: { arguments: '/test.txt"}' } },
      ];

      for (const tc of chunks) {
        const idx = tc.index ?? 0;
        if (!toolCallAccum.has(idx)) {
          toolCallAccum.set(idx, { name: '', arguments: '' });
        }
        const acc = toolCallAccum.get(idx);
        if (tc.function?.name) acc.name = tc.function.name;
        if (tc.function?.arguments) acc.arguments += tc.function.arguments;
      }

      // Assemble
      const toolCalls = [...toolCallAccum.entries()]
        .sort(([a], [b]) => a - b)
        .map(([, tc]) => ({
          function: {
            name: tc.name,
            arguments: safeParseJSON(tc.arguments) || {},
          },
        }));

      expect(toolCalls).toHaveLength(1);
      expect(toolCalls[0].function.name).toBe('read_file');
      expect(toolCalls[0].function.arguments).toEqual({ path: '/tmp/test.txt' });
    });

    test('accumulates multiple parallel tool calls', () => {
      const toolCallAccum = new Map();

      const chunks = [
        { index: 0, function: { name: 'bash', arguments: '{"comm' } },
        { index: 1, function: { name: 'read_file', arguments: '{"path' } },
        { index: 0, function: { arguments: 'and":"ls"}' } },
        { index: 1, function: { arguments: '":"/etc/hosts"}' } },
      ];

      for (const tc of chunks) {
        const idx = tc.index ?? 0;
        if (!toolCallAccum.has(idx)) {
          toolCallAccum.set(idx, { name: '', arguments: '' });
        }
        const acc = toolCallAccum.get(idx);
        if (tc.function?.name) acc.name = tc.function.name;
        if (tc.function?.arguments) acc.arguments += tc.function.arguments;
      }

      const toolCalls = [...toolCallAccum.entries()]
        .sort(([a], [b]) => a - b)
        .map(([, tc]) => ({
          function: {
            name: tc.name,
            arguments: safeParseJSON(tc.arguments) || {},
          },
        }));

      expect(toolCalls).toHaveLength(2);
      expect(toolCalls[0].function.name).toBe('bash');
      expect(toolCalls[0].function.arguments).toEqual({ command: 'ls' });
      expect(toolCalls[1].function.name).toBe('read_file');
      expect(toolCalls[1].function.arguments).toEqual({ path: '/etc/hosts' });
    });
  });

  describe('SSE line parsing', () => {
    test('extracts payload from SSE data lines', () => {
      const lines = [
        'data: {"id":"123","choices":[{"delta":{"content":"Hello"}}]}',
        '',
        'data: {"id":"123","choices":[{"delta":{"content":" world"}}]}',
        '',
        'data: [DONE]',
      ];

      const tokens = [];
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed || !trimmed.startsWith('data: ')) continue;
        const payload = trimmed.slice(6);
        if (payload === '[DONE]') continue;
        const parsed = safeParseJSON(payload);
        if (parsed?.choices?.[0]?.delta?.content) {
          tokens.push(parsed.choices[0].delta.content);
        }
      }

      expect(tokens).toEqual(['Hello', ' world']);
    });

    test('handles reasoning_content as thinking', () => {
      const line = 'data: {"choices":[{"delta":{"reasoning_content":"Let me think..."}}]}';
      const payload = line.slice(6);
      const parsed = safeParseJSON(payload);
      const delta = parsed?.choices?.[0]?.delta;
      expect(delta.reasoning_content).toBe('Let me think...');
    });

    test('extracts usage stats from final chunk', () => {
      const line = 'data: {"choices":[],"usage":{"prompt_tokens":150,"completion_tokens":50,"total_tokens":200}}';
      const payload = line.slice(6);
      const parsed = safeParseJSON(payload);
      expect(parsed.usage).toEqual({
        prompt_tokens: 150,
        completion_tokens: 50,
        total_tokens: 200,
      });
    });
  });

  describe('maxTokens capping', () => {
    test('caps to provider max_tokens when lower', () => {
      const provider = { type: 'openai', max_tokens: 2048 };
      const requested = 32768;
      const effective = require('../src/inference').outputLimit(provider, requested);
      expect(effective).toBe(2048);
    });

    test('uses default 4096 when provider max_tokens not set', () => {
      const provider = { type: 'openai' };
      const requested = 32768;
      const effective = require('../src/inference').outputLimit(provider, requested);
      expect(effective).toBe(4096);
    });

    test('uses requested when lower than cap', () => {
      const provider = { type: 'openai', max_tokens: 16384 };
      const requested = 8192;
      const effective = require('../src/inference').outputLimit(provider, requested);
      expect(effective).toBe(8192);
    });
  });

  describe('provider config', () => {
    test('getProvider returns ollama by default', () => {
      const { getProvider } = require('../src/connections');
      mockProvider = { type: 'ollama' };
      expect(getProvider().type).toBe('ollama');
    });

    test('getProvider returns openai config when set', () => {
      mockProvider = {
        type: 'openai',
        base_url: 'https://api.openai.com/v1',
        api_key: 'sk-test',
        model: 'gpt-4o',
        max_tokens: 4096,
      };
      const { getProvider } = require('../src/connections');
      const p = getProvider();
      expect(p.type).toBe('openai');
      expect(p.model).toBe('gpt-4o');
    });
  });

  // The real stream reader against a small local server that answers the way
  // model servers do.
  describe('errors the server sends inside the stream', () => {
    const http = require('http');
    const { streamChat } = require('../src/ollama');
    let server;
    let events = [];   // what the next request is answered with

    beforeAll((done) => {
      server = http.createServer((req, res) => {
        req.resume();
        req.on('end', () => {
          res.writeHead(200, { 'Content-Type': 'text/event-stream' });
          for (const e of events) res.write(e);
          res.end();
        });
      });
      server.listen(0, '127.0.0.1', done);
    });
    afterAll((done) => { server.close(done); });
    beforeEach(() => {
      mockProvider = { type: 'openai', base_url: `http://127.0.0.1:${server.address().port}/v1`, model: 'test-model', max_tokens: 4096 };
    });

    const data = obj => `data: ${JSON.stringify(obj)}\n\n`;
    const ask = () => streamChat({ messages: [{ role: 'user', content: 'hi' }], tools: [], maxTokens: 256 });

    // What LM Studio sends for a request larger than the window the model was loaded with
    const lmStudioOverflow = () => {
      const inner = JSON.stringify({ error: { code: 400, message: 'request (13453 tokens) exceeds the available context size (8192 tokens), try increasing it', type: 'exceed_context_size_error', n_prompt_tokens: 13453, n_ctx: 8192 } });
      const message = `Engine protocol predict request returned 400: ${inner}`;
      return `event: error\ndata: ${JSON.stringify({ error: { message }, message })}\n\n`;
    };

    test('a refused request is an error that says why, not an empty answer', async () => {
      events = [lmStudioOverflow()];
      const err = await ask().then(() => null, e => e);
      expect(err).toBeInstanceOf(Error);
      expect(err.message).toContain('exceeds the available context size (8192 tokens)');
      expect(err.message).not.toContain('Engine protocol');   // the engine's own message, unwrapped
      expect(err.message).not.toContain('{');
    });

    test('an error given as plain text is passed on', async () => {
      events = [data({ error: 'the model crashed' })];
      await expect(ask()).rejects.toThrow('the model crashed');
    });

    test('an error after part of an answer keeps the part and says what happened', async () => {
      events = [
        data({ choices: [{ delta: { content: 'The answer starts' } }] }),
        data({ error: { message: 'out of memory' } }),
      ];
      const out = await ask();
      expect(out.response).toContain('The answer starts');
      expect(out.response).toContain('*Inference error: out of memory*');
    });

    test('an ordinary answer is unchanged, and one cut off at the limit says so', async () => {
      events = [
        data({ choices: [{ delta: { content: 'ready' } }] }),
        data({ choices: [{ delta: {}, finish_reason: 'stop' }] }),
        data({ choices: [], usage: { prompt_tokens: 12, completion_tokens: 1, total_tokens: 13 } }),
        'data: [DONE]\n\n',
      ];
      const whole = await ask();
      expect(whole.response).toBe('ready');
      expect(whole.truncated).toBe(false);
      expect(whole.stats.prompt_eval_count).toBe(12);

      events = [
        data({ choices: [{ delta: { content: 'ready and' } }] }),
        data({ choices: [{ delta: {}, finish_reason: 'length' }] }),
        'data: [DONE]\n\n',
      ];
      const cut = await ask();
      expect(cut.response).toBe('ready and');
      expect(cut.truncated).toBe(true);
    });
  });
});
