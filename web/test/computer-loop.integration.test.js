// Integration tests: how the tool loop (tools.js runToolLoop) handles the
// `computer` tool — what goes to the model, what goes to the user's Live View,
// and how a mid-step approval travels. The computer tool itself is mocked here
// (its own behaviour is covered by computer-elements.test.js).

const fs = require('fs');
const path = require('path');
const os = require('os');

// ── Module mocks (must be before requires) ──

// Constants — use temp directory for sessions
const mockTestDir = path.join(os.tmpdir(), `pre-test-computerloop-${Date.now()}`);
jest.mock('../src/constants', () => {
  const p = require('path');
  return {
    MODEL: 'test-model',
    MODEL_CTX: 8192,
    OLLAMA_PORT: 11434,
    PRE_DIR: mockTestDir,
    MAX_TOOL_TURNS: 35,
    SESSIONS_DIR: p.join(mockTestDir, 'sessions'),
    MEMORY_DIR: p.join(mockTestDir, 'memory'),
    ARTIFACTS_DIR: p.join(mockTestDir, 'artifacts'),
    CONNECTIONS_FILE: p.join(mockTestDir, 'connections.json'),
    COMFYUI_FILE: p.join(mockTestDir, 'comfyui.json'),
    CRON_FILE: p.join(mockTestDir, 'cron.json'),
    QUICK_ACTIONS_FILE: p.join(mockTestDir, 'quick-actions.json'),
    ONBOARDING_FILE: p.join(mockTestDir, 'onboarding.json'),
    RESEARCH_AGENT_MAX_TURNS: 30,
    RESEARCH_MAX_SECTIONS: 8,
    RESEARCH_MAX_SOURCES: 5,
  };
});

// Ollama — controlled by test
jest.mock('../src/ollama');

// Context — return simple system prompt
jest.mock('../src/context', () => ({
  buildSystemPrompt: jest.fn().mockReturnValue('You are PRE, a helpful assistant.'),
  buildSystemPromptAsync: jest.fn().mockResolvedValue('You are PRE, a helpful assistant.'),
  getActiveConnections: jest.fn().mockReturnValue([]),
  isComfyUIInstalled: jest.fn().mockReturnValue(false),
}));

// Tools-defs — return minimal tool set (integration test tests the loop, not defs)
jest.mock('../src/tools-defs', () => ({
  buildToolDefs: jest.fn().mockReturnValue([
    { type: 'function', function: { name: 'computer', description: 'Operate desktop apps', parameters: { type: 'object', properties: { action: { type: 'string' } }, required: ['action'] } } },
  ]),
}));

// The computer tool — each test scripts what it returns
jest.mock('../src/tools/computer', () => ({
  computerUse: jest.fn(),
  isAvailable: jest.fn().mockReturnValue(true),
  elementControlAvailable: jest.fn().mockReturnValue(true),
  resetSafety: jest.fn(),
  restoreFocus: jest.fn(),
  setTargetApp: jest.fn(),
  maximizeTargetWindow: jest.fn(),
  recordableArgs: jest.fn().mockReturnValue(null),
  warmup: jest.fn(),
}));

// MCP — no external tools
jest.mock('../src/mcp', () => ({
  getConnectedTools: jest.fn().mockReturnValue([]),
  getAllTools: jest.fn().mockReturnValue([]),
  loadConfig: jest.fn().mockReturnValue({ servers: {} }),
}));

// Custom tools — none
jest.mock('../src/custom-tools', () => ({
  loadCustomTools: jest.fn().mockReturnValue([]),
  getCustomToolFn: jest.fn().mockReturnValue(null),
}));

// Background intelligence — no-ops
jest.mock('../src/memory', () => ({
  autoExtract: jest.fn().mockResolvedValue([]),
}));
jest.mock('../src/experience', () => ({
  reflect: jest.fn().mockResolvedValue([]),
  getRecentLessons: jest.fn().mockReturnValue([]),
}));
jest.mock('../src/skills', () => ({
  analyzeForSkills: jest.fn().mockResolvedValue([]),
  getSkillContext: jest.fn().mockReturnValue(''),
}));
jest.mock('../src/knowledge-graph', () => ({
  autoExtractGraph: jest.fn().mockResolvedValue(undefined),
  buildGraphContext: jest.fn().mockResolvedValue(''),
}));
jest.mock('../src/calibration', () => ({
  detectFeedback: jest.fn(),
  getContextBlock: jest.fn().mockReturnValue(''),
}));

// Hooks — no-ops
jest.mock('../src/hooks', () => ({
  runHooks: jest.fn().mockReturnValue({ blocked: false }),
  loadHooks: jest.fn().mockReturnValue({}),
}));

// Argus — no-ops
jest.mock('../src/argus', () => ({
  observeEvent: jest.fn(),
  setToolLoopActive: jest.fn(),
  getReaction: jest.fn().mockResolvedValue(null),
}));

// Telemetry — no-ops
jest.mock('../src/telemetry', () => ({
  record: jest.fn(),
}));

// Chronos — no-ops
jest.mock('../src/chronos', () => ({
  getTimeContext: jest.fn().mockReturnValue(''),
}));

// Compression — passthrough
jest.mock('../src/compression', () => ({
  compressIfNeeded: jest.fn().mockImplementation((_sid, history) => Promise.resolve(history)),
  calibrate: jest.fn(),
  estimateMessageTokens: jest.fn().mockImplementation((messages) => {
    let chars = 0;
    for (const m of (messages || [])) {
      if (m.content) chars += String(m.content).length;
      if (m.tool_calls) chars += JSON.stringify(m.tool_calls).length;
    }
    return Math.ceil(chars / 4);
  }),
}));

// Router — always standard tier
jest.mock('../src/router', () => ({
  classify: jest.fn().mockReturnValue({ tier: 'standard', reason: 'test', strippedMessage: null }),
  getTier: jest.fn().mockReturnValue({ tools: true }),
  getModelForTier: jest.fn().mockReturnValue(null),
}));

// Connections — local ollama provider
jest.mock('../src/connections', () => ({
  getProvider: jest.fn().mockReturnValue({ type: 'ollama' }),
}));

// Tool tiers — all tools active
jest.mock('../src/tool-tiers', () => ({
  getActiveDomains: jest.fn().mockReturnValue(new Set(['core', 'intelligence'])),
  resolveKeywords: jest.fn(),
}));

// Inference queue — immediate slot acquisition
jest.mock('../src/inference-queue', () => ({
  slotManager: {
    acquireSlot: jest.fn().mockResolvedValue({ release: jest.fn() }),
  },
}));

// ── Requires (after mocks) ──

const ollama = require('../src/ollama');
const computer = require('../src/tools/computer');
const { runToolLoop } = require('../src/tools');
const sessions = require('../src/sessions');

beforeAll(() => {
  fs.mkdirSync(path.join(mockTestDir, 'sessions'), { recursive: true });
});
afterAll(() => {
  fs.rmSync(mockTestDir, { recursive: true, force: true });
});

let counter = 0;
const freshSessionId = () => `test-computer-${Date.now()}-${++counter}`;
const STATS = { eval_count: 5, eval_duration: 5e7, prompt_eval_count: 40, prompt_eval_duration: 4e8 };

/** The model asks for one computer step, then answers in text. */
function scriptModel(args, finalText = 'Done.') {
  ollama.streamChat
    .mockResolvedValueOnce({ response: '', thinking: '', toolCalls: [{ function: { name: 'computer', arguments: args } }], stats: STATS })
    .mockResolvedValueOnce({ response: finalText, thinking: '', toolCalls: null, stats: STATS });
}

async function run(sessionId, extra = {}) {
  const events = [];
  sessions.appendMessage(sessionId, { role: 'user', content: 'do it' });
  await runToolLoop({
    sessionId, cwd: '/tmp', send: (e) => events.push(e), signal: null,
    onConfirmRequest: null, userMessage: 'do it', needsTitle: false, ...extra,
  });
  return events;
}

/** Everything the model was sent on its second call, as one string. */
const secondCallText = () => JSON.stringify(ollama.streamChat.mock.calls[1][0].messages);

describe('runToolLoop — computer tool', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    ollama.getActiveProvider.mockReturnValue({ type: 'ollama' });
    ollama.runWithProviderOverride.mockImplementation((_provider, fn) => fn());
  });

  test('an element step: text for the model, picture and highlight for the Live View only', async () => {
    computer.computerUse.mockResolvedValueOnce(JSON.stringify({
      action: 'click', app: 'Notes', message: 'Clicked button "Save"',
      text: 'Clicked button "Save"\nWindow closed: "Untitled"',
      preview: 'PREVIEWBYTES', screen: { width: 900, height: 560 }, highlight: [764, 490, 104, 38],
    }));
    scriptModel({ action: 'click', element: 'Save' });
    const events = await run(freshSessionId());

    const shot = events.find((e) => e.type === 'browser_screenshot');
    expect(shot).toMatchObject({
      tool: 'computer', action: 'click', app: 'Notes', screenshot: 'PREVIEWBYTES',
      message: 'Clicked button "Save"', screen: { width: 900, height: 560 }, highlight: [764, 490, 104, 38],
    });
    expect(shot.point).toBeUndefined();

    const result = events.find((e) => e.type === 'tool_result');
    expect(result.status).toBe('done');
    expect(result.output).toBe('Clicked button "Save"\nWindow closed: "Untitled"');
    expect(shot.id).toBe(result.id);

    // The model reads the plain text and is not handed the preview image.
    const toolMsg = ollama.streamChat.mock.calls[1][0].messages.find((m) => m.role === 'tool');
    expect(toolMsg.content).toBe('<tool_response name="computer">\nClicked button "Save"\nWindow closed: "Untitled"</tool_response>');
    expect(secondCallText()).not.toContain('PREVIEWBYTES');
  });

  test('a step that attaches a screenshot: the model gets the image too', async () => {
    computer.computerUse.mockResolvedValueOnce(JSON.stringify({
      action: 'see', app: 'Paint', message: 'Paint — window "Canvas"',
      text: 'Paint — window "Canvas"\nFew elements are readable here; screenshot attached.',
      screenshot: 'SHOTBYTES', screen: { width: 800, height: 600 },
    }));
    scriptModel({ action: 'see', app: 'Paint' });
    const events = await run(freshSessionId());

    expect(events.find((e) => e.type === 'browser_screenshot').screenshot).toBe('SHOTBYTES');
    expect(events.find((e) => e.type === 'tool_result').output).toContain('screenshot attached');
    const toolMsg = ollama.streamChat.mock.calls[1][0].messages.find((m) => m.role === 'tool');
    expect(toolMsg.content).not.toContain('SHOTBYTES'); // not inlined as text…
    expect(secondCallText()).toContain('SHOTBYTES');     // …but sent as an image
  });

  test('a screenshot the user asked for goes to the model, to the Live View, and into the chat as a picture that stays', async () => {
    // Wherever the picture was taken (here, or on the user's computer through
    // the host bridge), it arrives as bytes and is kept by the server.
    const png = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.alloc(300, 7)]);
    const b64 = png.toString('base64');
    computer.computerUse.mockResolvedValueOnce(JSON.stringify({
      action: 'screenshot', app: 'Google Chrome', message: 'Screenshot captured (1600x1034)',
      screenshot: b64, screen: { width: 1600, height: 1034 },
    }));
    ollama.streamChat
      .mockResolvedValueOnce({ response: '', thinking: '', toolCalls: [{ function: { name: 'screenshot', arguments: {} } }], stats: STATS })
      .mockResolvedValueOnce({ response: 'Here it is.', thinking: '', toolCalls: null, stats: STATS });
    const sessionId = freshSessionId();
    const events = await run(sessionId);

    const card = events.find((e) => e.type === 'image_generated');
    expect(card).toBeDefined();
    expect(card.prompt).toBe('Screenshot — Google Chrome');
    expect(card.path).toMatch(/^\/artifacts\/screenshots\/screenshot-\d{8}-\d{6}-[a-z0-9]+\.png$/);
    const file = path.join(mockTestDir, ...card.path.split('/').filter(Boolean));
    expect(fs.readFileSync(file).equals(png)).toBe(true);

    expect(events.find((e) => e.type === 'browser_screenshot')).toMatchObject({ tool: 'screenshot', screenshot: b64 });
    const result = events.find((e) => e.type === 'tool_result');
    expect(result.failed).toBe(false);
    expect(result.output).toContain('The user can see this picture in the chat now');
    expect(result.output).not.toContain(b64);
    expect(secondCallText()).toContain(b64); // the model is sent the picture as an image

    // Reopening the conversation shows the picture again.
    const kept = sessions.getSession(sessionId).find((m) => m.role === 'display');
    expect(kept).toMatchObject({ display: 'image', path: card.path, prompt: 'Screenshot — Google Chrome' });
  });

  test('a computer step with a picture is not added to the chat: that is what the Live View is for', async () => {
    computer.computerUse.mockResolvedValueOnce(JSON.stringify({ action: 'see', app: 'Paint', text: 'Paint', screenshot: 'SHOTBYTES' }));
    scriptModel({ action: 'see', app: 'Paint' });
    const events = await run(freshSessionId());
    expect(events.find((e) => e.type === 'image_generated')).toBeUndefined();
  });

  test('a click by coordinates reports where it landed', async () => {
    computer.computerUse.mockResolvedValueOnce(JSON.stringify({
      action: 'click', x: 120, y: 48, screenshot: 'SHOTBYTES', message: 'Clicked at (120, 48)',
    }));
    scriptModel({ action: 'click', x: 120, y: 48 });
    const events = await run(freshSessionId());
    expect(events.find((e) => e.type === 'browser_screenshot').point).toEqual([120, 48]);
  });

  test('a failed step reaches the model and the card as an error, with no picture event', async () => {
    computer.computerUse.mockResolvedValueOnce('Error: nothing here is called "Export". Buttons: Cancel, Save');
    scriptModel({ action: 'click', element: 'Export' });
    const events = await run(freshSessionId());
    expect(events.find((e) => e.type === 'browser_screenshot')).toBeUndefined();
    expect(events.find((e) => e.type === 'tool_result').output).toMatch(/^Error: nothing here is called "Export"/);
    const toolMsg = ollama.streamChat.mock.calls[1][0].messages.find((m) => m.role === 'tool');
    expect(toolMsg.content).toContain('\nError: nothing here is called "Export"');
  });

  test('a risky step asks the user, and a refusal is honoured', async () => {
    computer.computerUse.mockImplementationOnce(async (_args, ctx) => {
      const ok = await ctx.confirm({ reason: '"Delete" may delete, send, pay for or authorise something', summary: 'click the button "Delete"', app: 'Notes' });
      return ok ? 'Clicked button "Delete"' : 'Error: not approved — the user declined this step.';
    });
    scriptModel({ action: 'click', element: 'Delete' });
    const asked = [];
    const events = await run(freshSessionId(), {
      onConfirmRequest: async (id, tool, args) => { asked.push({ id, tool, args }); return false; },
    });

    expect(asked).toHaveLength(1);
    expect(asked[0].tool).toBe('computer');
    expect(asked[0].args).toMatchObject({
      action: 'click', element: 'Delete',
      _confirm: { summary: 'click the button "Delete"', app: 'Notes' },
    });
    const call = events.find((e) => e.type === 'tool_call');
    expect(asked[0].id).toBe(`${call.id}_c1`);
    expect(events.find((e) => e.type === 'tool_result').output).toMatch(/^Error: not approved/);
  });

  test('without anyone to ask, a step is not blocked by the loop', async () => {
    let answer;
    computer.computerUse.mockImplementationOnce(async (_args, ctx) => {
      answer = await ctx.confirm({ reason: 'r', summary: 's', app: 'a' });
      return 'ok';
    });
    scriptModel({ action: 'click', element: 'Delete' });
    await run(freshSessionId());
    expect(answer).toBe(true);
  });

  test('the Stop signal is handed to the tool, and the safety latch resets on a new message', async () => {
    const controller = new AbortController();
    computer.computerUse.mockResolvedValueOnce('ok');
    scriptModel({ action: 'see' });
    await run(freshSessionId(), { signal: controller.signal });
    expect(computer.computerUse.mock.calls[0][1].signal).toBe(controller.signal);
    expect(computer.resetSafety).toHaveBeenCalled();
  });
});
