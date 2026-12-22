// The host bridge: a PRE server with no screen (a container) and a helper on
// the user's own computer, over real HTTP on loopback. The desktop on the
// helper's side is a stand-in — these tests are about the wire, the two-way
// proof of the token, and what the server offers the model once a helper is
// attached. (The real desktop tools are tested in computer-*.test.js.)

const http = require('http');
const os = require('os');
const path = require('path');
const express = require('express');
const proto = require('../src/host-bridge-proto');
const { HostBridgeAgent } = require('../src/host-bridge-agent');

const TOKEN = proto.newToken();
const ENV = ['PRE_DESKTOP', 'PRE_IN_CONTAINER', 'PRE_HOST_BRIDGE_TOKEN', 'PRE_HOST_BRIDGE_TOKEN_FILE'];
const saved = {};

let hub;
let desktop;
let server;
let url;
let agents;

/** A made-up desktop on the helper's side. */
function fakeDesktop(over = {}) {
  const calls = [];
  const local = {
    calls,
    resets: 0,
    dones: 0,
    describe: () => ({
      os: 'macos',
      label: 'macOS 15.5',
      container: false,
      session: { ok: true, reason: '' },
      tools: ['computer', 'screenshot', 'window_list', 'window_focus', 'display_info', 'open_app', 'clipboard_read', 'clipboard_write', 'notify'],
      computer: {
        available: true,
        elementControl: true,
        tool: { name: 'computer', description: 'Operate desktop applications for the user (host).', properties: { action: { type: 'string', description: 'see|click' }, element: { type: 'string' } }, required: ['action'] },
        prompt: '\nCOMPUTER USE (Desktop Automation):\nkey="cmd+s" works at any time.\n',
      },
      ...(over.describe || {}),
    }),
    permissions: async () => ({ accessibility: true, screenRecording: true, ...(over.permissions || {}) }),
    run: async (tool, args, ctx) => {
      calls.push({ tool, args });
      if (over.run) return over.run(tool, args, ctx);
      if (tool === 'window_list') return 'Finder\nSafari';
      if (tool === 'screenshot') return JSON.stringify({ action: 'screenshot', screenshot: 'QUJD', screen: { width: 1600, height: 1000 }, message: 'Screenshot' });
      if (tool === 'computer' && args.action === 'click') {
        const ok = await ctx.confirm({ reason: 'the label says "Delete"', summary: 'click "Delete"', app: 'Finder' });
        return ok ? JSON.stringify({ action: 'click', text: 'Clicked "Delete".' }) : 'Error: The user did not approve this step';
      }
      if (tool === 'computer' && args.action === 'wait') {
        return new Promise((resolve) => { ctx.signal.addEventListener('abort', () => resolve('Error: stopped'), { once: true }); });
      }
      return `done: ${tool}`;
    },
    reset: () => { local.resets += 1; },
    turnDone: () => { local.dones += 1; },
    recordable: (args) => ({ ...args, element: 'Delete' }),
    warmup: async () => true,
  };
  return local;
}

function startAgent(local = fakeDesktop(), opts = {}) {
  const log = [];
  const agent = new HostBridgeAgent({
    url, token: TOKEN, local, log: (l) => log.push(l),
    timeouts: { retryMin: 30, retryMax: 120, refused: 150, redescribe: 80, idle: 4000 },
    ...opts,
  });
  const running = agent.run();
  agents.push({ agent, running });
  return { agent, running, local, log };
}

async function until(fn, ms = 5000) {
  const t = Date.now();
  while (!(await fn())) {
    if (Date.now() - t > ms) throw new Error('timed out waiting');
    await new Promise((r) => setTimeout(r, 15));
  }
}

async function listen() {
  const app = express();
  app.use('/host-bridge', hub.router());
  app.use(express.json());
  server = http.createServer(app);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  url = `http://127.0.0.1:${server.address().port}`;
}

function post(pathname, body, headers = {}) {
  return fetch(`${url}/host-bridge/${pathname}`, { method: 'POST', headers: { 'content-type': 'application/octet-stream', ...headers }, body: typeof body === 'string' ? body : JSON.stringify(body) });
}

beforeEach(async () => {
  for (const k of ENV) saved[k] = process.env[k];
  process.env.PRE_HOST_BRIDGE_TOKEN = TOKEN;
  process.env.PRE_DESKTOP = '0';        // the server's side has no screen…
  process.env.PRE_IN_CONTAINER = '1';   // …because it is a container
  hub = require('../src/host-bridge');
  desktop = require('../src/desktop');
  hub._reset();
  desktop._forget();
  agents = [];
  jest.spyOn(console, 'log').mockImplementation(() => {});
  jest.spyOn(console, 'warn').mockImplementation(() => {});
  await listen();
});

afterEach(async () => {
  for (const { agent, running } of agents) { agent.stop(); await running; }
  hub._reset();
  desktop._forget();
  if (typeof server.closeAllConnections === 'function') server.closeAllConnections();
  await new Promise((r) => server.close(r));
  for (const k of ENV) { if (saved[k] === undefined) delete process.env[k]; else process.env[k] = saved[k]; }
  jest.restoreAllMocks();
});

describe('attaching', () => {
  test('a helper with the token attaches, and the server knows the computer it speaks for', async () => {
    expect(desktop.where()).toBe('none');
    const { log } = startAgent();
    await until(() => hub.connected());
    expect(desktop.where()).toBe('host');
    expect(hub.status()).toMatchObject({ configured: true, connected: true, os: 'macos', label: 'macOS 15.5' });
    expect(hub.hello().permissions).toEqual({ accessibility: true, screenRecording: true });
    // (The server counts the helper as attached a moment before the helper has read that.)
    await until(() => /connected to 127\.0\.0\.1/.test(log.join('\n')));
  });

  test('the token itself never crosses the wire', async () => {
    const seen = [];
    const app = express();
    app.use((req, _res, next) => {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => seen.push(`${req.url} ${JSON.stringify(req.headers)} ${Buffer.concat(chunks).toString('utf-8')}`));
      next();
    });
    app.use('/host-bridge', hub.router());
    const spy = http.createServer(app);
    await new Promise((r) => spy.listen(0, '127.0.0.1', r));
    const agent = new HostBridgeAgent({ url: `http://127.0.0.1:${spy.address().port}`, token: TOKEN, local: fakeDesktop(), timeouts: { idle: 4000 } });
    const running = agent.run();
    await until(() => hub.connected());
    await hub.call('window_list', {});
    agent.stop();
    await running;
    spy.closeAllConnections();
    await new Promise((r) => spy.close(r));
    expect(seen.length).toBeGreaterThanOrEqual(3);
    expect(seen.join('\n')).not.toContain(TOKEN);
  });

  test('a helper with another token is refused, and the attached one stays', async () => {
    startAgent();
    await until(() => hub.connected());
    const stranger = new HostBridgeAgent({ url, token: proto.newToken(), local: fakeDesktop() });
    await expect(stranger.connectOnce()).rejects.toMatchObject({ refused: true });
    expect(hub.connected()).toBe(true);
  });

  test('a helper refuses a server that does not hold its token — before saying anything about the computer', async () => {
    // Something else took the port: it answers /connect, but cannot prove the token.
    const app = express();
    const got = [];
    app.post('/host-bridge/connect', (_req, res) => res.json({ v: proto.PROTOCOL, nonce: proto.nonce(), proof: 'f'.repeat(64) }));
    app.post('/host-bridge/attach', (req, res) => { got.push(req.url); res.status(200).end(); });
    const impostor = http.createServer(app);
    await new Promise((r) => impostor.listen(0, '127.0.0.1', r));
    const local = fakeDesktop();
    const agent = new HostBridgeAgent({ url: `http://127.0.0.1:${impostor.address().port}`, token: TOKEN, local });
    await expect(agent.connectOnce()).rejects.toThrow(/does not hold this bridge's token/);
    expect(got).toEqual([]);            // it never got as far as describing the desktop
    expect(local.calls).toEqual([]);
    await new Promise((r) => impostor.close(r));
  });

  test('a server proof cannot be replayed to attach: the attach needs the token too', async () => {
    const offer = await (await post('connect', { v: proto.PROTOCOL, nonce: proto.nonce() })).json();
    expect(offer.proof).toMatch(/^[0-9a-f]{64}$/);
    const r = await post('attach', { nonce: offer.nonce, proof: offer.proof, hello: fakeDesktop().describe() });
    expect(r.status).toBe(401);
    // …and the offer is used up.
    const again = await post('attach', { nonce: offer.nonce, proof: 'x', hello: {} });
    expect(again.status).toBe(401);
    expect(hub.connected()).toBe(false);
  });

  test('without a token on the server the routes do not exist', async () => {
    delete process.env.PRE_HOST_BRIDGE_TOKEN;
    process.env.PRE_HOST_BRIDGE_TOKEN_FILE = path.join(os.tmpdir(), `pre-none-${process.pid}-${Date.now()}`);
    hub._reset();
    expect(hub.configured()).toBe(false);
    expect((await post('connect', { v: proto.PROTOCOL, nonce: proto.nonce() })).status).toBe(404);
    const agent = new HostBridgeAgent({ url, token: TOKEN, local: fakeDesktop() });
    await expect(agent.connectOnce()).rejects.toMatchObject({ refused: true, message: expect.stringMatching(/no host bridge token/) });
  });

  test('a token that is too short is not a token', () => {
    process.env.PRE_HOST_BRIDGE_TOKEN = 'short';
    hub._reset();
    expect(hub.configured()).toBe(false);
  });

  test('a helper from another protocol version is told so', async () => {
    const r = await post('connect', { v: proto.PROTOCOL + 1, nonce: proto.nonce() });
    expect(r.status).toBe(409);
    expect((await r.json()).error).toMatch(/same PRE version/);
  });

  test('a second helper replaces the first', async () => {
    const first = startAgent(fakeDesktop({ describe: { label: 'macOS one' } }));
    await until(() => hub.connected());
    first.agent.stop();          // it will not reconnect and fight for the seat
    await first.running;
    await until(() => !hub.connected());
    startAgent(fakeDesktop({ describe: { label: 'macOS two' } }));
    await until(() => hub.connected() && hub.hello().label === 'macOS two');
  });

  test('plain http is only for this computer', () => {
    expect(HostBridgeAgent.addressProblem('http://127.0.0.1:7749')).toBe('');
    expect(HostBridgeAgent.addressProblem('http://localhost:7749')).toBe('');
    expect(HostBridgeAgent.addressProblem('http://[::1]:7749')).toBe('');
    expect(HostBridgeAgent.addressProblem('https://deck.example.net')).toBe('');
    expect(HostBridgeAgent.addressProblem('http://192.168.1.20:7749')).toMatch(/not this computer/);
    expect(HostBridgeAgent.addressProblem('http://deck.local:7749')).toMatch(/use https/);
    expect(HostBridgeAgent.addressProblem('ftp://x')).toMatch(/neither http nor https/);
    expect(HostBridgeAgent.addressProblem('nonsense')).toMatch(/not an address/);
  });
});

describe('running desktop tools on the user\'s computer', () => {
  test('a call goes there and its result comes back as the tool wrote it', async () => {
    const { local } = startAgent();
    await until(() => hub.connected());
    expect(await desktop.run('window_list', {})).toBe('Finder\nSafari');
    const shot = JSON.parse(await desktop.run('screenshot', {}));
    expect(shot).toMatchObject({ action: 'screenshot', screenshot: 'QUJD', screen: { width: 1600, height: 1000 } });
    expect(local.calls.map((c) => c.tool)).toEqual(['window_list', 'screenshot']);
  });

  test('the dispatcher and the tool list use it: the model gets the host\'s own computer tool', async () => {
    startAgent();
    await until(() => hub.connected());
    const { buildToolDefs } = require('../src/tools-defs');
    const defs = buildToolDefs();
    const names = defs.map((t) => t.function.name);
    expect(names).toEqual(expect.arrayContaining(['computer', 'screenshot', 'window_list', 'clipboard_read', 'notify']));
    const computer = defs.find((t) => t.function.name === 'computer');
    expect(computer.function.description).toBe('Operate desktop applications for the user (host).');
    expect(computer.function.parameters.properties.element).toBeDefined();

    const { executeTool } = require('../src/tools');
    expect(await executeTool('window_list', {}, process.cwd(), {})).toBe('Finder\nSafari');
  });

  test('the system prompt says which computer the desktop tools act on, and that files are not shared', async () => {
    startAgent();
    await until(() => hub.connected());
    const { buildSystemPrompt } = require('../src/context');
    const prompt = buildSystemPrompt(process.cwd());
    expect(prompt).toMatch(/THE USER'S COMPUTER \(macOS 15\.5\)/);
    expect(prompt).toMatch(/You run in a container/);
    expect(prompt).toMatch(/These tools act on the user's computer[^\n]*`computer`[^\n]*`screenshot`/);
    expect(prompt).toMatch(/do not share files or programs/);
    expect(prompt).toMatch(/the way macOS does/);
    // The computer tool's guidance is the host's (macOS keys), though this side is "Linux in a container".
    expect(prompt).toMatch(/key="cmd\+s" works at any time/);
    expect(prompt).not.toMatch(/NO DESKTOP/);
  });

  test('a risky step is asked about in the conversation; yes lets it run', async () => {
    startAgent();
    await until(() => hub.connected());
    const asked = [];
    const out = await desktop.run('computer', { action: 'click', element: '[4] Delete' }, { confirm: async (d) => { asked.push(d); return true; } });
    expect(asked).toEqual([{ reason: 'the label says "Delete"', summary: 'click "Delete"', app: 'Finder' }]);
    expect(JSON.parse(out).text).toBe('Clicked "Delete".');
    // What can be replayed comes from the computer that did it.
    expect(desktop.recordable({ action: 'click', element: '[4] Delete' })).toEqual({ action: 'click', element: 'Delete' });
  });

  test('no, an error while asking, and nobody to ask all mean no', async () => {
    startAgent();
    await until(() => hub.connected());
    expect(await desktop.run('computer', { action: 'click' }, { confirm: async () => false })).toMatch(/did not approve/);
    expect(await desktop.run('computer', { action: 'click' }, { confirm: async () => { throw new Error('dialog closed'); } })).toMatch(/did not approve/);
    expect(await desktop.run('computer', { action: 'click' }, {})).toMatch(/did not approve/);
  });

  test('Stop reaches the helper and ends the step there', async () => {
    const { local } = startAgent();
    await until(() => hub.connected());
    const stop = new AbortController();
    const pending = desktop.run('computer', { action: 'wait', seconds: 30 }, { signal: stop.signal });
    await until(() => local.calls.length === 1);
    stop.abort();
    expect(await pending).toMatch(/^Error: stopped by the user/);
    // The helper is free again.
    expect(await desktop.run('window_list', {})).toBe('Finder\nSafari');
  });

  test('a step that never finishes is given up on, and the helper is told to stop', async () => {
    const { local } = startAgent();
    await until(() => hub.connected());
    hub._timeouts.call = 150;
    try {
      const out = await desktop.run('computer', { action: 'wait', seconds: 30 });
      expect(out).toMatch(/did not finish this step within/);
      expect(await desktop.run('window_list', {})).toBe('Finder\nSafari');
      expect(local.calls.length).toBe(2);
    } finally {
      hub._timeouts.call = 180000;
    }
  });

  test('the helper going away during a step ends the step with an honest answer', async () => {
    const { agent, running, local } = startAgent();
    await until(() => hub.connected());
    const pending = desktop.run('computer', { action: 'wait', seconds: 30 });
    await until(() => local.calls.length === 1);
    agent.stop();
    await running;
    const out = await pending;
    expect(out).toMatch(/^Error: the connection to the user's computer was lost during this step/);
    expect(out).toMatch(/may or may not have finished/);
    expect(desktop.where()).toBe('none');
    expect(await desktop.run('screenshot', {})).toMatch(/helper .* is not running/);
  });

  test('a picture of several megabytes gets through', async () => {
    const big = 'A'.repeat(6 * 1024 * 1024);
    startAgent(fakeDesktop({ run: async () => JSON.stringify({ action: 'screenshot', screenshot: big }) }));
    await until(() => hub.connected());
    const out = await desktop.run('screenshot', {});
    expect(JSON.parse(out).screenshot.length).toBe(big.length);
  });

  test('a new user message and the end of a reply reach the helper', async () => {
    const { local } = startAgent();
    await until(() => hub.connected());
    desktop.reset();
    desktop.turnDone();
    await until(() => local.resets === 1 && local.dones === 1);
  });

  test('calls run one at a time, in the order they were made', async () => {
    const order = [];
    startAgent(fakeDesktop({ run: async (tool, args) => { order.push(`start ${args.n}`); await new Promise((r) => setTimeout(r, 20)); order.push(`end ${args.n}`); return `ok ${args.n}`; } }));
    await until(() => hub.connected());
    const out = await Promise.all([1, 2, 3].map((n) => desktop.run('window_list', { n })));
    expect(out).toEqual(['ok 1', 'ok 2', 'ok 3']);
    expect(order).toEqual(['start 1', 'end 1', 'start 2', 'end 2', 'start 3', 'end 3']);
  });

  test('a tool that throws on the helper comes back as a failure, not a hang', async () => {
    startAgent(fakeDesktop({ run: async () => { throw new Error('the helper tripped\nstack…'); } }));
    await until(() => hub.connected());
    expect(await desktop.run('window_list', {})).toBe('Error: the helper tripped');
  });
});

describe('what the computer\'s owner allows', () => {
  test('"tools" in the helper\'s settings limits what the server may ask for — and what the model is offered', async () => {
    const { local } = startAgent(fakeDesktop(), { allow: ['screenshot', 'window_list'] });
    await until(() => hub.connected());
    expect(desktop.describe().tools).toEqual(['screenshot', 'window_list']);
    expect(desktop.describe().computer).toMatchObject({ available: false, reason: expect.stringMatching(/has not allowed the computer tool/) });
    const { buildToolDefs } = require('../src/tools-defs');
    const names = buildToolDefs().map((t) => t.function.name);
    expect(names).toContain('screenshot');
    expect(names).not.toContain('computer');
    expect(names).not.toContain('clipboard_read');
    // Asked anyway: refused on the server, never sent.
    expect(await desktop.run('clipboard_read', {})).toMatch(/not available on the user's computer/);
    expect(await desktop.run('computer', { action: 'see' })).toMatch(/has not allowed the computer tool/);
    expect(local.calls).toEqual([]);
    expect(desktop.promptBlock()).toMatch(/The `computer` tool is not available there/);
  });

  test('the helper itself refuses a tool outside the list, whatever the server sends', async () => {
    const local = fakeDesktop();
    const agent = new HostBridgeAgent({ url, token: TOKEN, local, allow: ['screenshot'] });
    const sent = [];
    agent.attached = true;
    agent._send = async (obj) => { sent.push(obj); return true; };
    await agent._runCall({ id: 7, tool: 'clipboard_read', args: {} });
    expect(local.calls).toEqual([]);
    expect(sent[0]).toMatchObject({ type: 'result', id: 7, output: expect.stringMatching(/has not allowed clipboard_read/) });
  });

  test('a computer with a screen but no way to operate apps offers the rest, and says why', async () => {
    startAgent(fakeDesktop({ describe: { os: 'linux', label: 'Debian 12 (X11)', tools: ['screenshot', 'window_list', 'notify'], computer: { available: false, reason: 'neither way of operating apps is installed' } } }));
    await until(() => hub.connected());
    expect(desktop.status()).toMatchObject({ where: 'host', os: 'linux', computer: 'none', reason: 'neither way of operating apps is installed' });
    expect(desktop.promptBlock()).toMatch(/THE USER'S COMPUTER \(Debian 12 \(X11\)\)/);
    expect(desktop.promptBlock()).toMatch(/the way Linux does/);
  });
});

describe('events from the helper', () => {
  async function attachByHand() {
    const hostNonce = proto.nonce();
    const offer = await (await post('connect', { v: proto.PROTOCOL, nonce: hostNonce })).json();
    expect(proto.same(offer.proof, proto.serverProof(TOKEN, hostNonce, offer.nonce))).toBe(true);
    const res = await post('attach', { nonce: offer.nonce, proof: proto.hostProof(TOKEN, offer.nonce, hostNonce), hello: fakeDesktop().describe() });
    expect(res.status).toBe(200);
    const reader = res.body.getReader();
    const first = JSON.parse(new TextDecoder().decode((await reader.read()).value).split('\n')[0]);
    expect(first.type).toBe('attached');
    return { id: first.session, key: proto.sessionKey(TOKEN, offer.nonce, hostNonce), reader };
  }
  const event = (s, seq, body, mac) => post('event', body, {
    'x-pre-bridge-session': s.id, 'x-pre-bridge-seq': String(seq),
    'x-pre-bridge-mac': mac || proto.signEvent(s.key, seq, Buffer.from(body)),
  });

  test('an event needs the session, a fresh number and a signature over its exact bytes', async () => {
    const s = await attachByHand();
    const body = JSON.stringify({ type: 'pong' });
    expect((await event(s, 1, body)).status).toBe(200);
    expect((await event(s, 1, body)).status).toBe(401);                       // replayed
    expect((await event(s, 2, body, 'f'.repeat(64))).status).toBe(401);       // forged
    expect((await event({ ...s, id: 'someone-else' }, 3, body)).status).toBe(401);
    expect((await event(s, 3, `${body} `, proto.signEvent(s.key, 3, Buffer.from(body)))).status).toBe(401); // altered
    expect((await event(s, 3, body)).status).toBe(200);
    await s.reader.cancel();
  });

  test('a result for a call nobody made is ignored', async () => {
    const s = await attachByHand();
    const body = JSON.stringify({ type: 'result', id: 999, output: 'surprise' });
    expect((await event(s, 1, body)).status).toBe(200);
    expect(hub.connected()).toBe(true);
    await s.reader.cancel();
  });

  test('the helper says so when what its computer can do changes', async () => {
    let label = 'macOS 15.5';
    startAgent(fakeDesktop({ describe: { get label() { return label; } } }));
    await until(() => hub.connected());
    const changes = [];
    hub.on('change', (s) => changes.push(s));
    label = 'macOS 15.6';
    await until(() => hub.hello().label === 'macOS 15.6');
    expect(changes.length).toBeGreaterThanOrEqual(1);
  });
});

describe('what the server keeps of the helper\'s description', () => {
  test('only the shapes PRE uses, cut to size', () => {
    const h = hub.cleanHello({
      os: 'windows', label: 'W'.repeat(500), session: { ok: true, reason: '' },
      tools: ['screenshot', 'bash', 'computer', 'made_up'],
      computer: { available: true, elementControl: true, tool: { name: 'computer', description: 'd'.repeat(9000), properties: { action: { type: 'string' } }, required: ['action', 7] }, prompt: 'p'.repeat(20000) },
      permissions: { accessibility: 'yes', screenRecording: false },
      extra: { anything: true },
    });
    expect(h.label.length).toBe(80);
    expect(h.tools).toEqual(['computer', 'screenshot']);       // desktop tools only, in PRE's order
    expect(h.computer.tool.description.length).toBe(4000);
    expect(h.computer.tool.required).toEqual(['action']);
    expect(h.computer.prompt.length).toBe(12000);
    expect(h.permissions).toEqual({ accessibility: null, screenRecording: false });
    expect(h.extra).toBeUndefined();
  });

  test('no screen there means nothing to offer', () => {
    const h = hub.cleanHello({ os: 'linux', label: 'Debian 12', session: { ok: false, reason: 'no screen session' }, tools: ['screenshot', 'computer'], computer: { available: true, tool: { name: 'computer', properties: {} }, prompt: 'x' } });
    expect(h.tools).toEqual([]);
    expect(h.computer.available).toBe(false);
  });

  test('an unknown system, or no description, is not a desktop', () => {
    expect(hub.cleanHello({ os: 'beos' })).toBeNull();
    expect(hub.cleanHello(null)).toBeNull();
  });

  test('a computer tool that is not the computer tool is dropped', () => {
    const h = hub.cleanHello({ os: 'macos', session: { ok: true }, tools: ['computer', 'screenshot'], computer: { available: true, tool: { name: 'bash', properties: {} }, prompt: 'x' } });
    expect(h.computer.available).toBe(false);
    expect(h.tools).toEqual(['screenshot']);
  });
});

describe('staying connected', () => {
  test('the helper waits for a server that is not up yet, and attaches when it is', async () => {
    if (typeof server.closeAllConnections === 'function') server.closeAllConnections();
    const port = server.address().port;
    await new Promise((r) => server.close(r));
    const { log } = startAgent();
    await new Promise((r) => setTimeout(r, 150));
    expect(hub.connected()).toBe(false);
    expect(log.join('\n')).toMatch(/no PRE server answers at 127\.0\.0\.1/);
    const app = express();
    app.use('/host-bridge', hub.router());
    server = http.createServer(app);
    await new Promise((r) => server.listen(port, '127.0.0.1', r));
    await until(() => hub.connected());
  });

  test('after the server drops the connection the helper comes back by itself', async () => {
    const { log } = startAgent();
    await until(() => hub.connected());
    const first = hub.status().since;
    hub.close();                                   // as a server restart would
    expect(hub.connected()).toBe(false);
    await until(() => hub.connected());
    expect(hub.status().since).toBeGreaterThanOrEqual(first);
    await until(() => log.filter((l) => /^connected to/.test(l)).length === 2);
  });

  test('the page is told when the desktop comes and goes', async () => {
    const seen = [];
    desktop.onChange((s) => seen.push(s.where));
    const { agent, running } = startAgent();
    await until(() => hub.connected());
    agent.stop();
    await running;
    await until(() => !hub.connected());
    expect(seen).toEqual(expect.arrayContaining(['host', 'none']));
  });
});
