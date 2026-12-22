// Integration tests for src/tools/agents.js — agent spawn, timeouts, tool execution
jest.mock('../src/constants');
// Mock ollama at the module boundary — tests cross-module flow, not Ollama HTTP
jest.mock('../src/ollama');
// Mock MCP so tool-defs doesn't fail
jest.mock('../src/mcp', () => ({
  getConnectedTools: jest.fn().mockReturnValue([]),
  getAllTools: jest.fn().mockReturnValue([]),
  loadConfig: jest.fn().mockReturnValue({ servers: {} }),
}));

// Mock http so ensureModelReady's raw Ollama calls don't hit the network.
// This is needed because agents.js uses http.get(/api/ps) and http.request(/api/generate)
// directly, bypassing the mocked ollama module.
jest.mock('http', () => {
  const actual = jest.requireActual('http');
  return {
    ...actual,
    get: jest.fn((url, cb) => {
      // Simulate /api/ps returning the model as loaded
      const res = new (require('events').EventEmitter)();
      res.statusCode = 200;
      process.nextTick(() => {
        res.emit('data', JSON.stringify({ models: [{ name: 'pre-gemma4:latest' }] }));
        res.emit('end');
      });
      if (cb) cb(res);
      const req = new (require('events').EventEmitter)();
      req.setTimeout = jest.fn();
      req.destroy = jest.fn();
      return req;
    }),
    request: jest.fn((opts, cb) => {
      // Simulate /api/generate returning success
      const res = new (require('events').EventEmitter)();
      res.statusCode = 200;
      process.nextTick(() => {
        res.emit('data', JSON.stringify({ response: 'ok' }));
        res.emit('end');
      });
      if (cb) cb(res);
      const req = new (require('events').EventEmitter)();
      req.write = jest.fn();
      req.end = jest.fn();
      return req;
    }),
  };
});

const ollama = require('../src/ollama');
const { spawnAgent, spawnMulti, listAgents } = require('../src/tools/agents');

// Helper: mock streamChat to return a simple text response (no tool calls)
function mockSimpleResponse(response) {
  return () => Promise.resolve({
    response,
    thinking: '',
    toolCalls: null,
    stats: { eval_count: 50, eval_duration: 1e9 },
  });
}

// Helper: mock streamChat that returns tool calls on first call, text on subsequent
function mockToolThenText(toolCalls, finalResponse) {
  let callCount = 0;
  return () => {
    callCount++;
    if (callCount === 1) {
      return Promise.resolve({
        response: '',
        thinking: '',
        toolCalls,
        stats: {},
      });
    }
    return Promise.resolve({
      response: finalResponse,
      thinking: '',
      toolCalls: null,
      stats: {},
    });
  };
}

describe('agents — integration', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    // Default: healthy Ollama
    ollama.healthCheck.mockResolvedValue(true);
  });

  // ── ensureModelReady integration ──

  describe('pre-flight health check', () => {
    test('agent fails fast when Ollama is down', async () => {
      ollama.healthCheck.mockResolvedValue(false);
      ollama.streamChat.mockImplementation(mockSimpleResponse('should not reach'));

      const result = await spawnAgent({ task: 'test task' }, '/tmp');
      expect(result).toContain('Error');
      expect(result).toContain('Ollama is not running');
      expect(ollama.streamChat).not.toHaveBeenCalled();
    });

    test('agent proceeds when Ollama is healthy', async () => {
      ollama.streamChat.mockImplementation(mockSimpleResponse('Agent completed the task.'));

      const result = await spawnAgent({ task: 'list files' }, '/tmp');
      expect(result).toContain('Agent completed the task');
      expect(ollama.streamChat).toHaveBeenCalled();
    });
  });

  // ── The model is somewhere other than Ollama (LM Studio, llama.cpp, an API) ──

  describe('pre-flight with another model server', () => {
    const http = require('http');
    afterEach(() => { ollama.getActiveProvider.mockReset(); });

    test('an agent runs without Ollama when PRE is set to another server', async () => {
      ollama.getActiveProvider.mockReturnValue({ type: 'openai', base_url: 'http://127.0.0.1:1234/v1', model: 'local-model' });
      ollama.streamChat.mockImplementation(mockSimpleResponse('Done on LM Studio.'));

      const result = await spawnAgent({ task: 'list files' }, '/tmp');
      expect(result).toBe('Done on LM Studio.');
      // Ollama was never asked whether a model is loaded, nor told to load one
      expect(http.get).not.toHaveBeenCalled();
      expect(http.request).not.toHaveBeenCalled();
    });

    test('a server that is not answering is named for what it is', async () => {
      ollama.getActiveProvider.mockReturnValue({ type: 'llamacpp', port: 8080 });
      ollama.healthCheck.mockResolvedValue(false);

      const result = await spawnAgent({ task: 'test task' }, '/tmp');
      expect(result).toContain('Error');
      expect(result).toContain('llama.cpp server is not answering');
      expect(result).not.toContain('Ollama');
      expect(ollama.streamChat).not.toHaveBeenCalled();
    });
  });

  // ── Stop and timeouts end the agent's work, not just the wait for it ──

  describe('stopping an agent', () => {
    // A request that ends only when its signal fires, as a real one does
    const untilAborted = (seen) => (opts) => new Promise((_, reject) => {
      seen.push(opts.signal);
      if (opts.signal.aborted) return reject(new Error('Request aborted'));
      opts.signal.addEventListener('abort', () => reject(new Error('Request aborted')), { once: true });
    });

    test('Stop drops the request to the model and ends the agent', async () => {
      const seen = [];
      ollama.streamChat.mockImplementation(untilAborted(seen));
      const controller = new AbortController();
      const events = [];

      const pending = spawnAgent({ task: 'long job' }, '/tmp', (e) => events.push(e.type), { signal: controller.signal });
      while (seen.length === 0) await new Promise(r => setTimeout(r, 5));
      controller.abort();
      const result = await pending;

      expect(result).toBe('Error: Stopped by the user');
      expect(seen[0].aborted).toBe(true);
      expect(events).toEqual(['agent_started', 'agent_failed']);
      expect(ollama.streamChat).toHaveBeenCalledTimes(1);
    });

    test('an agent asked to start after Stop does not start', async () => {
      const controller = new AbortController();
      controller.abort();
      const result = await spawnAgent({ task: 'too late' }, '/tmp', undefined, { signal: controller.signal });
      expect(result).toContain('Stopped');
      expect(ollama.healthCheck).not.toHaveBeenCalled();
      expect(ollama.streamChat).not.toHaveBeenCalled();
    });

    test('Stop reaches every agent of spawn_multi', async () => {
      const seen = [];
      ollama.streamChat.mockImplementation(untilAborted(seen));
      const controller = new AbortController();

      const pending = spawnMulti({ tasks: ['one', 'two', 'three'] }, '/tmp', undefined, { signal: controller.signal });
      while (seen.length < 3) await new Promise(r => setTimeout(r, 5));
      controller.abort();
      const result = await pending;

      expect(seen.every(s => s.aborted)).toBe(true);
      expect(result.match(/Stopped by the user/g)).toHaveLength(3);
    });

    test('a timed-out agent drops its request instead of working on unseen', async () => {
      ollama.getActiveProvider.mockReturnValue({ type: 'openai', base_url: 'http://127.0.0.1:1234/v1' });
      const seen = [];
      ollama.streamChat.mockImplementation(untilAborted(seen));
      jest.useFakeTimers({ doNotFake: ['nextTick', 'setImmediate', 'queueMicrotask'] });
      try {
        const pending = spawnAgent({ task: 'hangs', timeout_minutes: 1 }, '/tmp');
        await jest.advanceTimersByTimeAsync(61 * 1000);
        const result = await pending;
        expect(result).toContain('timed out after 60s');
        expect(seen).toHaveLength(1);
        expect(seen[0].aborted).toBe(true);
      } finally {
        jest.useRealTimers();
        ollama.getActiveProvider.mockReset();
      }
    });

    test('no tool is run after Stop', async () => {
      const controller = new AbortController();
      let calls = 0;
      ollama.streamChat.mockImplementation(() => {
        calls++;
        controller.abort(); // Stop arrives while the model is answering
        return Promise.resolve({ response: '', toolCalls: [{ function: { name: 'bash', arguments: { command: 'echo should-not-run' } } }], stats: {} });
      });
      const tools = [];
      const result = await spawnAgent({ task: 'job' }, '/tmp', (e) => { if (e.type === 'agent_tool') tools.push(e.tool); }, { signal: controller.signal });
      expect(result).toContain('Stopped');
      expect(tools).toEqual([]);
      expect(calls).toBe(1);
    });
  });

  // ── Basic spawn and result ──

  describe('spawnAgent', () => {
    test('requires a task description', async () => {
      const result = await spawnAgent({}, '/tmp');
      expect(result).toContain('Error');
      expect(result).toContain('task');
    });

    test('creates a dedicated session for the agent', async () => {
      ollama.streamChat.mockImplementation(mockSimpleResponse('Research findings here.'));

      const statusEvents = [];
      await spawnAgent({ task: 'research project' }, '/tmp', (event) => {
        statusEvents.push(event);
      });

      const startEvent = statusEvents.find(e => e.type === 'agent_started');
      expect(startEvent).toBeDefined();
      expect(startEvent.id).toMatch(/^agent_/);
      expect(startEvent.sessionId).toBeTruthy();
      expect(startEvent.task).toBe('research project');

      const completeEvent = statusEvents.find(e => e.type === 'agent_completed');
      expect(completeEvent).toBeDefined();
      expect(completeEvent.duration).toBeGreaterThanOrEqual(0);
    });

    test('returns text response when model produces no tool calls', async () => {
      ollama.streamChat.mockImplementation(mockSimpleResponse('Here are 5 key findings about the topic.'));

      const result = await spawnAgent({ task: 'summarize findings' }, '/tmp');
      expect(result).toBe('Here are 5 key findings about the topic.');
    });

    test('executes tool calls and returns final summary', async () => {
      ollama.streamChat.mockImplementation(
        mockToolThenText(
          [{ function: { name: 'read_file', arguments: { path: '/tmp/test.txt' } } }],
          'The file contains test data.'
        )
      );

      const statusEvents = [];
      await spawnAgent({ task: 'read /tmp/test.txt' }, '/tmp', (event) => {
        statusEvents.push(event);
      });

      // Should have tried to execute the tool
      const toolEvent = statusEvents.find(e => e.type === 'agent_tool');
      expect(toolEvent).toBeDefined();
      expect(toolEvent.tool).toBe('read_file');

      // streamChat called at least twice: once for tool call, once for final response
      expect(ollama.streamChat.mock.calls.length).toBeGreaterThanOrEqual(2);
    });
  });

  // ── Timeout behavior ──

  describe('timeouts', () => {
    test('per-inference timeout rejects hung Ollama calls', async () => {
      // Mock a streamChat that never resolves
      ollama.streamChat.mockImplementation(() => new Promise(() => {}));

      const result = await spawnAgent({ task: 'should timeout' }, '/tmp');

      expect(result).toContain('Error');
      expect(result).toContain('timed out');
    }, 150000); // Jest timeout must exceed the 2-min inference timeout

    test('agent completes within max turns even with continuous tool calls', async () => {
      // Always return tool calls to keep looping
      ollama.streamChat.mockImplementation(() => Promise.resolve({
        response: '',
        toolCalls: [{ function: { name: 'bash', arguments: { command: 'echo hi' } } }],
        stats: {},
      }));

      const result = await spawnAgent({ task: 'infinite loop' }, '/tmp');

      // Agent should hit max turns (10), then try a summary (which also returns tool calls
      // but is called without tools, so it returns empty), then finish
      expect(ollama.streamChat.mock.calls.length).toBeGreaterThanOrEqual(10);
    }, 30000);

    // Helper: capture the wall-clock cap that spawnAgent's withTimeout schedules
    // without ever leaving a real long-running timer pinned to the event loop.
    // We pass through short delays (≤2s — needed by the rest of spawnAgent's
    // startup) but stub long delays (the agent timeout itself) with a no-op
    // handle. The hanging streamChat promise is enough to keep spawnAgent
    // suspended while we inspect the captured values.
    async function captureAgentTimeout(args) {
      const captured = [];
      const origSetTimeout = global.setTimeout;
      global.setTimeout = ((fn, ms, ...rest) => {
        captured.push(ms);
        if (ms > 2000) {
          // Long delay — return a fake handle so the timer never fires
          return { _faked: true };
        }
        return origSetTimeout(fn, ms, ...rest);
      });
      try {
        ollama.streamChat.mockImplementation(() => new Promise(() => {}));
        const p = spawnAgent(args, '/tmp');
        // Yield enough times for spawnAgent to reach its withTimeout call
        for (let i = 0; i < 5; i++) await new Promise(r => origSetTimeout(r, 20));
        p.catch(() => {}); // discard the hanging promise
        return captured;
      } finally {
        global.setTimeout = origSetTimeout;
      }
    }

    test('per-spawn timeout_minutes shortens the wall-clock cap', async () => {
      const captured = await captureAgentTimeout({ task: 'short cap', timeout_minutes: 3 });
      expect(captured).toContain(3 * 60 * 1000);
      expect(captured).not.toContain(10 * 60 * 1000);
    }, 10000);

    test('out-of-range timeout_minutes is clamped to the 60-minute max', async () => {
      const captured = await captureAgentTimeout({ task: 'way too long', timeout_minutes: 999 });
      expect(captured).toContain(60 * 60 * 1000);
      expect(captured).not.toContain(999 * 60 * 1000);
    }, 10000);

    test('omitted timeout_minutes falls back to the 10-minute default', async () => {
      const captured = await captureAgentTimeout({ task: 'default' });
      expect(captured).toContain(10 * 60 * 1000);
    }, 10000);
  });

  // ── spawnMulti (parallel agents) ──

  describe('spawnMulti', () => {
    test('requires non-empty tasks array', async () => {
      const result = await spawnMulti({}, '/tmp');
      expect(result).toContain('Error');

      const result2 = await spawnMulti({ tasks: [] }, '/tmp');
      expect(result2).toContain('Error');
    });

    test('rejects more than 5 tasks', async () => {
      const result = await spawnMulti({
        tasks: ['a', 'b', 'c', 'd', 'e', 'f'],
      }, '/tmp');
      expect(result).toContain('Error');
      expect(result).toContain('maximum 5');
    });

    test('runs multiple agents and collects results in order', async () => {
      let callNum = 0;
      ollama.streamChat.mockImplementation(() => {
        callNum++;
        return Promise.resolve({
          response: `Result for agent call ${callNum}`,
          toolCalls: null,
          stats: {},
        });
      });

      const result = await spawnMulti({
        tasks: ['find files', 'check status', 'read logs'],
      }, '/tmp');

      // Results should contain all 3 task headers in order
      expect(result).toContain('Task 1: find files');
      expect(result).toContain('Task 2: check status');
      expect(result).toContain('Task 3: read logs');
    });

    test('fires progress events for each agent', async () => {
      ollama.streamChat.mockImplementation(mockSimpleResponse('done'));

      const events = [];
      await spawnMulti({ tasks: ['a', 'b'] }, '/tmp', (event) => {
        events.push(event);
      });

      const progressEvent = events.find(e => e.type === 'agent_progress');
      expect(progressEvent).toBeDefined();
      expect(progressEvent.total).toBe(2);

      const startEvents = events.filter(e => e.type === 'agent_started');
      expect(startEvents.length).toBe(2);
    });
  });

  // ── listAgents ──

  describe('listAgents', () => {
    test('tracks spawned agents', async () => {
      ollama.streamChat.mockImplementation(mockSimpleResponse('done'));
      await spawnAgent({ task: 'tracked task' }, '/tmp');

      const list = listAgents();
      expect(list).toContain('tracked task');
      expect(list).toContain('completed');
    });
  });
});
