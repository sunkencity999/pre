// Terminal chat client (pre-cli): option parsing, how steps and confirmations
// are shown, and the conversation with the server — against a small stand-in
// WebSocket server, so no model or PRE server is needed.

const { WebSocketServer } = require('ws');
const { PassThrough } = require('stream');
const tc = require('../src/terminal-client');

/** A stand-in PRE server: records what it receives, replies as scripted. */
function startServer(onMessage) {
  return new Promise((resolve) => {
    const wss = new WebSocketServer({ port: 0, host: '127.0.0.1' }, () => {
      const received = [];
      const origins = [];
      wss.on('connection', (ws, req) => {
        origins.push(req.headers.origin);
        ws.on('message', (raw) => {
          const msg = JSON.parse(raw.toString());
          received.push(msg);
          if (onMessage) onMessage(msg, (event) => ws.send(JSON.stringify(event)), ws);
        });
      });
      const { port } = wss.address();
      resolve({ wss, port, received, origins, close: () => new Promise((r) => { for (const c of wss.clients) c.terminate(); wss.close(() => r()); }) });
    });
  });
}

function makeClient(port, extra = {}) {
  const output = new PassThrough();
  let text = '';
  output.on('data', (c) => { text += c.toString(); });
  const client = new tc.TerminalClient({
    url: `ws://127.0.0.1:${port}`, base: `http://127.0.0.1:${port}`, output, color: false, ...extra,
  });
  return { client, text: () => text };
}

const until = async (check, ms = 2000) => {
  const end = Date.now() + ms;
  while (Date.now() < end) { if (check()) return; await new Promise((r) => setTimeout(r, 10)); }
  throw new Error('timed out waiting');
};

describe('options', () => {
  test('defaults', () => {
    const o = tc.parseArgs([]);
    expect(o).toMatchObject({ host: '127.0.0.1', session: 'cli:terminal', prompt: null, yes: false, start: true });
    expect(Number.isInteger(o.port)).toBe(true);
  });

  test('flags, values and a bare prompt', () => {
    expect(tc.parseArgs(['-p', 'open Notes', '--port', '7751', '--yes', '--no-start', '--new']))
      .toMatchObject({ prompt: 'open Notes', port: 7751, yes: true, start: false, newSession: true });
    expect(tc.parseArgs(['what', 'time', 'is', 'it']).prompt).toBe('what time is it');
    expect(tc.parseArgs(['--session', 'cli:work', '--host', 'box.local', '--show-thinking', '--no-color']))
      .toMatchObject({ session: 'cli:work', host: 'box.local', showThinking: true, color: false });
  });

  test('bad input is explained', () => {
    expect(() => tc.parseArgs(['--port', 'abc'])).toThrow(/--port needs a number/);
    expect(() => tc.parseArgs(['--port'])).toThrow(/needs a value/);
    expect(() => tc.parseArgs(['--frobnicate'])).toThrow(/unknown option/);
  });

  test('usage covers the options and the in-chat commands', () => {
    const u = tc.usage();
    for (const word of ['--port', '--session', '--new', '--yes', '--no-start', '/new', '/computer', '/quit', 'Ctrl-C']) expect(u).toContain(word);
  });
});

describe('one-line descriptions', () => {
  test('desktop steps', () => {
    expect(tc.describeTool('computer', { action: 'click', element: '[12] Save', app: 'Notes' })).toBe('computer: click [12] Save · Notes');
    expect(tc.describeTool('computer', { action: 'menu', path: 'File > Save As…' })).toBe('computer: menu File > Save As…');
    expect(tc.describeTool('computer', { action: 'run', app: 'Calculator', steps: [{}, {}, {}] })).toBe('computer: 3 steps · Calculator');
    expect(tc.describeTool('computer', { action: 'see' })).toBe('computer: see');
    // typed text is not echoed
    expect(tc.describeTool('computer', { action: 'type', element: 'Password', text: 'hunter2' })).toBe('computer: type Password');
  });

  test('other tools show their main argument, shortened', () => {
    expect(tc.describeTool('bash', { command: 'ls -la' })).toBe('bash: ls -la');
    expect(tc.describeTool('memory_list', {})).toBe('memory_list');
    expect(tc.describeTool('bash', { command: 'x'.repeat(200) }).length).toBeLessThan(90);
  });

  test('results: one line, and a batch says where it stopped or how far it got', () => {
    expect(tc.summarizeResult('Opened Calculator.\nCalculator — window "Calculator"')).toEqual({ failed: false, line: 'Opened Calculator.' });
    expect(tc.summarizeResult('Error: No element matches "Sav".')).toEqual({ failed: true, line: 'Error: No element matches "Sav".' });
    expect(tc.summarizeResult('1. Clicked button "All Clear".\n2. Error: Element [1] is text "0", not "1".\nStopped at step 2; the remaining 5 step(s) were not run.'))
      .toEqual({ failed: true, line: 'step 2 failed: Element [1] is text "0", not "1".' });
    expect(tc.summarizeResult('1. Clicked button "7".\n2. Clicked button "Equals".\n\nChanges:\n~ [2] text "56"'))
      .toEqual({ failed: false, line: '2 steps done — Clicked button "Equals".' });
    expect(tc.summarizeResult('', 'cancelled')).toEqual({ failed: true, line: 'cancelled' });
  });

  test('confirmations: desktop steps in plain words, others by tool', () => {
    expect(tc.describeConfirm({ tool: 'computer', args: { _confirm: { summary: 'click button "Delete"', app: 'Notes', reason: '"Delete" may delete something.' } } }))
      .toEqual({ ask: 'PRE wants to click button "Delete" in Notes', why: '"Delete" may delete something' });
    expect(tc.describeConfirm({ tool: 'process_kill', args: { pid: 4242 } }))
      .toEqual({ ask: 'PRE wants to run process_kill {"pid":4242}', why: '' });
  });
});

describe('conversation with the server', () => {
  let server;
  afterEach(async () => { if (server) await server.close(); server = null; });

  test('connects as a local client and joins its session', async () => {
    server = await startServer();
    const { client } = makeClient(server.port, { session: 'cli:work' });
    await client.connect();
    await until(() => server.received.length === 1);
    expect(server.received[0]).toEqual({ type: 'switch_session', sessionId: 'cli:work' });
    expect(server.origins[0]).toBeUndefined(); // no Origin header: a non-browser client
    client.close();
  });

  test('streams the answer, shows each step, and resolves when the run ends', async () => {
    server = await startServer((msg, send) => {
      if (msg.type !== 'message') return;
      send({ type: 'thinking', content: 'private reasoning' });
      send({ type: 'tool_call', id: 't1', name: 'computer', args: { action: 'open', app: 'Calculator' } });
      send({ type: 'browser_screenshot', image: 'AAAA' });
      send({ type: 'tool_result', id: 't1', name: 'computer', output: 'Opened Calculator.\nCalculator — window', status: 'done' });
      send({ type: 'tool_call', id: 't2', name: 'bash', args: { command: 'date' } });
      send({ type: 'tool_result', id: 't2', name: 'bash', output: 'Thu', status: 'done' });
      send({ type: 'token', content: 'It is ' });
      send({ type: 'token', content: '56.' });
      send({ type: 'done', stats: { eval_count: 42 }, context: { pct: 3 } });
    });
    const { client, text } = makeClient(server.port);
    await client.connect();
    const result = await client.send('what is 7 times 8?');
    expect(result).toMatchObject({ ok: true, text: 'It is 56.', aborted: false });
    expect(server.received[1]).toEqual({ type: 'message', sessionId: 'cli:terminal', content: 'what is 7 times 8?' });
    const shown = text();
    expect(shown).toContain('[computer: open · Calculator]');
    expect(shown).toContain('→ Opened Calculator.');
    expect(shown).toContain('[bash: date]');
    expect(shown).not.toContain('Thu');               // ordinary tool output stays out of the way
    expect(shown).not.toContain('private reasoning'); // hidden unless asked for
    expect(shown).toContain('It is 56.\n');
    expect(shown).toContain('42 tokens · context 3%');
    expect(client.running).toBe(false);
    client.close();
  });

  test('--show-thinking prints the reasoning', async () => {
    server = await startServer((msg, send) => {
      if (msg.type !== 'message') return;
      send({ type: 'thinking', content: 'let me think' });
      send({ type: 'token', content: 'Done.' });
      send({ type: 'done', stats: {} });
    });
    const { client, text } = makeClient(server.port, { showThinking: true });
    await client.connect();
    await client.send('hi');
    expect(text()).toContain('let me think');
    client.close();
  });

  test('a failed step is shown as a failure', async () => {
    server = await startServer((msg, send) => {
      if (msg.type !== 'message') return;
      send({ type: 'tool_call', id: 't1', name: 'bash', args: { command: 'false' } });
      send({ type: 'tool_result', id: 't1', name: 'bash', output: 'Error: exit 1', status: 'done' });
      send({ type: 'done', stats: {} });
    });
    const { client, text } = makeClient(server.port);
    await client.connect();
    await client.send('run false');
    expect(text()).toContain('✗ Error: exit 1');
    client.close();
  });

  test('a step that needs approval asks, and the answer goes back', async () => {
    const asked = [];
    server = await startServer((msg, send) => {
      if (msg.type === 'message') {
        send({ type: 'tool_call', id: 't1', name: 'computer', args: { action: 'click', element: 'Delete' } });
        send({ type: 'confirm_request', id: 't1_c1', tool: 'computer', args: { _confirm: { summary: 'click button "Delete"', app: 'Notes', reason: 'It may delete something.' } } });
      }
      if (msg.type === 'confirm') {
        send({ type: 'tool_result', id: 't1', name: 'computer', output: msg.approved ? 'Clicked button "Delete".' : 'Error: The user did not approve this step.', status: 'done' });
        send({ type: 'done', stats: {} });
      }
    });
    const { client, text } = makeClient(server.port, { ask: async (q) => { asked.push(q); return false; } });
    await client.connect();
    await client.send('delete the note');
    expect(asked).toHaveLength(1);
    expect(asked[0]).toMatch(/allow\? y\/N/);
    expect(server.received.find((m) => m.type === 'confirm')).toEqual({ type: 'confirm', id: 't1_c1', approved: false });
    expect(text()).toContain('PRE wants to click button "Delete" in Notes');
    expect(text()).toContain('Why it asks: It may delete something');
    expect(text()).toContain('[declined]');
    client.close();
  });

  test('--yes approves without asking', async () => {
    server = await startServer((msg, send) => {
      if (msg.type === 'message') send({ type: 'confirm_request', id: 'c9', tool: 'process_kill', args: { pid: 1 } });
      if (msg.type === 'confirm') send({ type: 'done', stats: {} });
    });
    const { client, text } = makeClient(server.port, { yes: true, ask: async () => { throw new Error('should not ask'); } });
    await client.connect();
    await client.send('kill it');
    expect(server.received.find((m) => m.type === 'confirm')).toEqual({ type: 'confirm', id: 'c9', approved: true });
    expect(text()).toContain('approved (--yes)');
    client.close();
  });

  test('with nobody to ask, a confirmation is declined', async () => {
    server = await startServer((msg, send) => {
      if (msg.type === 'message') send({ type: 'confirm_request', id: 'c1', tool: 'computer', args: { _confirm: { summary: 'send the email' } } });
      if (msg.type === 'confirm') send({ type: 'done', stats: {} });
    });
    const { client } = makeClient(server.port); // default ask: no
    await client.connect();
    await client.send('send it');
    expect(server.received.find((m) => m.type === 'confirm').approved).toBe(false);
    client.close();
  });

  test('stop asks the server to cancel; the run ends as stopped', async () => {
    server = await startServer((msg, send) => {
      if (msg.type === 'message') send({ type: 'token', content: 'Working' });
      if (msg.type === 'cancel') send({ type: 'done', stats: {}, aborted: true });
    });
    const { client, text } = makeClient(server.port);
    await client.connect();
    expect(client.stop()).toBe(false); // nothing running yet
    const run = client.send('long task');
    await until(() => text().includes('Working'));
    expect(client.stop()).toBe(true);
    const result = await run;
    expect(result).toMatchObject({ ok: false, aborted: true });
    expect(server.received.some((m) => m.type === 'cancel')).toBe(true);
    client.close();
  });

  test('a server error is shown and fails the run', async () => {
    server = await startServer((msg, send) => {
      if (msg.type !== 'message') return;
      send({ type: 'error', message: 'model not loaded' });
      send({ type: 'done', stats: {} });
    });
    const { client, text } = makeClient(server.port);
    await client.connect();
    const result = await client.send('hi');
    expect(result).toMatchObject({ ok: false, error: 'model not loaded' });
    expect(text()).toContain('Error: model not loaded');
    client.close();
  });

  test('a server error ends the run by itself: the server sends no `done` after a failed reply', async () => {
    server = await startServer((msg, send) => {
      if (msg.type !== 'message') return;
      // what server.js sends when the model cannot be reached
      send({ type: 'error', message: 'connect ECONNREFUSED 127.0.0.1:9' });
    });
    const { client, text } = makeClient(server.port);
    await client.connect();
    const result = await client.send('hi');
    expect(result).toMatchObject({ ok: false, aborted: false, error: 'connect ECONNREFUSED 127.0.0.1:9' });
    expect(client.running).toBe(false);
    expect(text()).toContain('Error: connect ECONNREFUSED 127.0.0.1:9');
    // and the next message can be sent
    const again = await client.send('hi again');
    expect(again.ok).toBe(false);
    client.close();
  });

  test('the server going away mid-run ends the run with an explanation', async () => {
    server = await startServer((msg, send, ws) => { if (msg.type === 'message') ws.terminate(); });
    const { client } = makeClient(server.port);
    await client.connect();
    const result = await client.send('hi');
    expect(result.ok).toBe(false);
    expect(result.error).toMatch(/connection to the PRE server closed/);
  });

  test('only one run at a time; events outside a run are ignored', async () => {
    server = await startServer((msg, send) => {
      if (msg.type === 'switch_session') { send({ type: 'session_history', messages: [] }); send({ type: 'token', content: 'stray' }); }
      if (msg.type === 'message') setTimeout(() => send({ type: 'done', stats: {} }), 30);
    });
    const { client, text } = makeClient(server.port);
    await client.connect();
    await until(() => server.received.length === 1);
    await new Promise((r) => setTimeout(r, 50)); // let the stray event arrive before a run starts
    const first = client.send('one');
    expect(await client.send('two')).toMatchObject({ ok: false, error: 'A run is already in progress.' });
    await first;
    expect(text()).not.toContain('stray');
    client.close();
  });

  test('cannot reach a server: a clear error', async () => {
    const { client } = makeClient(1); // nothing listens on port 1
    await expect(client.connect()).rejects.toThrow(/Could not reach the PRE server/);
  });

  test('ensureServer: answers when one is up, explains when not and not allowed to start', async () => {
    const http = require('http');
    const srv = http.createServer((req, res) => { res.writeHead(req.url === '/api/status' ? 200 : 404); res.end('{}'); });
    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    const { port } = srv.address();
    await expect(tc.ensureServer({ base: `http://127.0.0.1:${port}`, port })).resolves.toEqual({ started: false });
    await new Promise((r) => srv.close(r));
    await expect(tc.ensureServer({ base: `http://127.0.0.1:${port}`, port, start: false })).rejects.toThrow(/No PRE server is answering/);
  });
});

describe('interactive prompt', () => {
  let server;
  afterEach(async () => { if (server) await server.close(); server = null; });

  test('sends lines, answers a y/N question from the keyboard, and quits', async () => {
    server = await startServer((msg, send) => {
      if (msg.type === 'message') send({ type: 'confirm_request', id: 'c1', tool: 'computer', args: { _confirm: { summary: 'click button "Send"', app: 'Mail' } } });
      if (msg.type === 'confirm') { send({ type: 'token', content: msg.approved ? 'Sent.' : 'Not sent.' }); send({ type: 'done', stats: {} }); }
    });
    const input = new PassThrough();
    const { client, text } = makeClient(server.port);
    await client.connect();
    const finished = tc.interactive(client, { input, output: client.out });
    input.write('send the draft\n');
    await until(() => text().includes('allow? y/N'));
    input.write('y\n');
    await until(() => text().includes('Sent.'));
    input.write('/session\n');
    await until(() => text().includes('cli:terminal\n'));
    input.write('/nonsense\n');
    await until(() => text().includes('Unknown command'));
    input.write('/quit\n');
    expect(await finished).toBe(0);
    expect(server.received.find((m) => m.type === 'confirm')).toEqual({ type: 'confirm', id: 'c1', approved: true });
    expect(server.received.filter((m) => m.type === 'message').map((m) => m.content)).toEqual(['send the draft']);
  });
});
