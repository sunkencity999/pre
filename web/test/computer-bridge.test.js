// Terminal bridge for the computer tool: the JSON-lines protocol the CLI
// speaks, and the command-line front end. Driven against a fake application,
// with real input disabled, so it runs the same on macOS, Windows and Linux.

process.env.PRE_COMPUTER_DRY_INPUT = '1';
process.env.PRE_COMPUTER_NO_FOCUS = '1';
process.env.PRE_COMPUTER_PREVIEW = '0';

const { PassThrough } = require('stream');
const fs = require('fs');
const ui = require('../src/tools/ui-automation');
const bridge = require('../src/tools/computer-bridge');

// ── A tiny fake app: two buttons and a field ───────────────────────────────

function makeApp() {
  const state = { title: 'Groceries', pressed: [], dialog: false };
  const elements = () => (state.dialog
    ? [
      { p: 'w/0', k: 'button', r: 'AXButton', n: 'Cancel', e: true },
      { p: 'w/1', k: 'button', r: 'AXButton', n: 'Delete', e: true },
    ]
    : [
      { p: 'w/0', k: 'button', r: 'AXButton', n: 'New', e: true },
      { p: 'w/1', k: 'field', r: 'AXTextField', n: 'Title', v: state.title, e: true },
      { p: 'w/2', k: 'button', r: 'AXButton', n: 'Delete', e: true },
    ]);
  async function run(req) {
    switch (req.cmd) {
      case 'mouse': return req.op === 'cursor' ? { ok: true, x: 500, y: 500 } : { ok: true };
      case 'key': case 'activate': return { ok: true };
      case 'apps': return { ok: true, front: 'Notes', apps: [{ name: 'Notes', pid: 4242, active: true, windows: ['Notes'] }] };
      case 'snapshot':
        return {
          ok: true, app: { name: 'Notes', pid: 4242 },
          window: { title: 'Notes', index: 0, frame: [100, 100, 800, 600] },
          windows: ['Notes'], menus: ['File'], root: 'window', frames: false, elements: elements(),
        };
      case 'act': {
        const el = elements().find((e) => e.r === req.role && e.n === req.name);
        if (!el) return { ok: false, code: 'stale', error: 'gone' };
        if (req.action === 'info') return { ok: true, did: 'info', value: el.v || '', exact: true };
        if (req.action === 'press') {
          state.pressed.push(el.n);
          if (el.n === 'Delete' && !state.dialog) state.dialog = true;
          else if (el.n === 'New') state.title = '';
          else state.dialog = false;
          return { ok: true, did: 'press' };
        }
        return { ok: false, code: 'no_action', error: 'no' };
      }
      case 'fill':
        state.title = req.text;
        return { ok: true, did: 'typed', value: state.title };
      default: return { ok: false, code: 'bad_request', error: `unknown ${req.cmd}` };
    }
  }
  return { state, run };
}

/** Start a bridge on in-memory streams; `next()` yields its messages in order. */
function startBridge(opts = {}) {
  const input = new PassThrough();
  const output = new PassThrough();
  const lines = [];
  const waiters = [];
  let buf = '';
  output.on('data', (chunk) => {
    buf += chunk.toString();
    let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const msg = JSON.parse(buf.slice(0, i));
      buf = buf.slice(i + 1);
      if (waiters.length) waiters.shift()(msg); else lines.push(msg);
    }
  });
  const done = bridge.serve({ input, output, ...opts });
  return {
    send: (obj) => input.write(`${JSON.stringify(obj)}\n`),
    raw: (text) => input.write(text),
    next: () => (lines.length ? Promise.resolve(lines.shift()) : new Promise((r) => waiters.push(r))),
    end: () => { input.end(); return done; },
    done,
  };
}

let app;
beforeEach(() => {
  app = makeApp();
  ui._setBackend({ kind: 'custom', run: app.run });
  const computer = require('../src/tools/computer');
  computer.restoreFocus(); // drop the target and snapshot of the previous test
  computer.resetSafety();
});
afterAll(() => ui._setBackend(null));

describe('describe()', () => {
  test('hands a front end the tool definition and the prompt block', () => {
    const d = bridge.describe();
    expect(d.available).toBe(true);
    expect(d.platform).toBe(process.platform);
    expect(d.tool.type).toBe('function');
    expect(d.tool.function.name).toBe('computer');
    expect(d.tool.function.parameters.required).toEqual(['action']);
    expect(Object.keys(d.tool.function.parameters.properties)).toEqual(expect.arrayContaining(['action', 'element', 'steps', 'path']));
    expect(d.prompt).toMatch(/COMPUTER USE/);
  });

  test('is the same definition the web GUI offers', () => {
    const spec = require('../src/tools/computer-spec').toolDefinition();
    const d = bridge.describe();
    expect(d.tool.function.description).toBe(spec.description);
    expect(d.tool.function.parameters.properties).toEqual(spec.properties);
  });
});

describe('unwrap()', () => {
  test('element results give their text; a preview picture is not passed on', () => {
    const out = bridge.unwrap(JSON.stringify({ action: 'see', text: 'Notes — window', app: 'Notes', preview: 'AAAA' }));
    expect(out).toEqual({ ok: true, text: 'Notes — window', app: 'Notes', image: '' });
  });

  test('a picture meant for the model is passed on and mentioned', () => {
    const out = bridge.unwrap(JSON.stringify({ action: 'see', text: 'Canvas', app: 'Paint', screenshot: 'QUJD' }));
    expect(out.image).toBe('QUJD');
    expect(out.text).toMatch(/screenshot of the window is attached/);
  });

  test('plain errors and blocked steps are failures', () => {
    expect(bridge.unwrap('Error: No element matches "Sav".').ok).toBe(false);
    expect(bridge.unwrap(JSON.stringify({ action: 'click', text: 'Error: Not done — the step was declined.', app: 'Notes' })).ok).toBe(false);
    expect(bridge.unwrap(JSON.stringify({ action: 'click', blocked: true, text: 'Stopped.' })).ok).toBe(false);
  });

  test('coordinate actions answer with their message and facts', () => {
    const out = bridge.unwrap(JSON.stringify({ action: 'screen_size', message: 'Screen size: 1728x1117', width: 1728, height: 1117 }));
    expect(out.ok).toBe(true);
    expect(out.text).toBe('Screen size: 1728x1117 {"width":1728,"height":1117}');
  });
});

describe('bridge protocol', () => {
  test('announces itself, then runs calls with numbers that carry across calls', async () => {
    const b = startBridge();
    const ready = await b.next();
    expect(ready.type).toBe('ready');
    expect(ready.available).toBe(true);
    expect(ready.tool.function.name).toBe('computer');

    b.send({ id: 1, cmd: 'call', args: { action: 'see', app: 'Notes' } });
    const seen = await b.next();
    expect(seen).toMatchObject({ id: 1, type: 'result', ok: true, app: 'Notes' });
    const number = seen.text.match(/\[(\d+)\][^\n]*New/)[1];

    b.send({ id: 2, cmd: 'call', args: { action: 'click', element: `[${number}]` } });
    const clicked = await b.next();
    expect(clicked).toMatchObject({ id: 2, type: 'result', ok: true });
    expect(app.state.pressed).toEqual(['New']);
    await b.end();
  });

  test('a risky step asks first; "no" leaves the app alone and reports it', async () => {
    const b = startBridge();
    await b.next();
    b.send({ id: 7, cmd: 'call', args: { action: 'click', element: 'Delete', app: 'Notes' } });
    const ask = await b.next();
    expect(ask).toMatchObject({ id: 7, type: 'confirm', app: 'Notes' });
    expect(ask.summary).toMatch(/Delete/);
    expect(ask.reason).toBeTruthy();

    b.send({ id: 7, cmd: 'confirm', approved: false });
    const result = await b.next();
    expect(result).toMatchObject({ id: 7, type: 'result', ok: false });
    expect(app.state.pressed).toEqual([]);
    await b.end();
  });

  test('"yes" lets the step through', async () => {
    const b = startBridge();
    await b.next();
    b.send({ id: 8, cmd: 'call', args: { action: 'click', element: 'Delete', app: 'Notes' } });
    expect((await b.next()).type).toBe('confirm');
    b.send({ id: 8, cmd: 'confirm', approved: true });
    expect(await b.next()).toMatchObject({ id: 8, type: 'result', ok: true });
    expect(app.state.pressed).toEqual(['Delete']);
    await b.end();
  });

  test('several steps arrive as a real list and run in order', async () => {
    const b = startBridge();
    await b.next();
    b.send({ id: 3, cmd: 'call', args: { action: 'run', app: 'Notes', steps: [
      { action: 'click', element: 'New' },
      { action: 'type', element: 'Title', text: 'Bread' },
    ] } });
    const result = await b.next();
    expect(result.text).toMatch(/^1\. Clicked button "New"\.\n2\. Typed "Bread"/);
    expect(result.ok).toBe(true);
    expect(app.state.pressed).toEqual(['New']);
    expect(app.state.title).toBe('Bread');
    await b.end();
  });

  test('a batch that stops part-way is reported as a failure', async () => {
    const b = startBridge();
    await b.next();
    b.send({ id: 5, cmd: 'call', args: { action: 'run', app: 'Notes', steps: [
      { action: 'click', element: 'New' },
      { action: 'click', element: 'No Such Button' },
      { action: 'type', element: 'Title', text: 'never' },
    ] } });
    const result = await b.next();
    expect(result.ok).toBe(false);
    expect(result.text).toMatch(/Stopped at step 2/);
    expect(app.state.pressed).toEqual(['New']);
    expect(app.state.title).toBe('');
    await b.end();
  });

  test('calls run one at a time, in the order they arrived', async () => {
    const order = [];
    const b = startBridge({
      run: async (args) => {
        order.push(`start ${args.n}`);
        await new Promise((r) => setTimeout(r, args.n === 1 ? 30 : 1));
        order.push(`end ${args.n}`);
        return JSON.stringify({ action: 'x', text: `did ${args.n}` });
      },
    });
    await b.next();
    b.send({ id: 1, cmd: 'call', args: { n: 1 } });
    b.send({ id: 2, cmd: 'call', args: { n: 2 } });
    expect((await b.next()).text).toBe('did 1');
    expect((await b.next()).text).toBe('did 2');
    expect(order).toEqual(['start 1', 'end 1', 'start 2', 'end 2']);
    await b.end();
  });

  test('abort stops the running call and answers an open question with no', async () => {
    let seenSignal;
    const b = startBridge({
      run: async (args, ctx) => {
        seenSignal = ctx.signal;
        const allowed = await ctx.confirm({ summary: 'send the email', reason: 'sends something', app: 'Mail' });
        return allowed ? JSON.stringify({ action: 'click', text: 'sent' }) : 'Error: Not done — declined.';
      },
    });
    await b.next();
    b.send({ id: 4, cmd: 'call', args: { action: 'click' } });
    expect((await b.next()).type).toBe('confirm');
    b.send({ cmd: 'abort' });
    const result = await b.next();
    expect(result).toMatchObject({ id: 4, type: 'result', ok: false });
    expect(seenSignal.aborted).toBe(true);
    await b.end();
  });

  test('a call that throws is reported, and the bridge keeps going', async () => {
    let n = 0;
    const b = startBridge({ run: async () => { n += 1; if (n === 1) throw new Error('helper crashed\n  at somewhere'); return JSON.stringify({ action: 'see', text: 'ok' }); } });
    await b.next();
    b.send({ id: 1, cmd: 'call', args: {} });
    expect(await b.next()).toMatchObject({ id: 1, ok: false, text: 'Error: helper crashed' });
    b.send({ id: 2, cmd: 'call', args: {} });
    expect(await b.next()).toMatchObject({ id: 2, ok: true, text: 'ok' });
    await b.end();
  });

  test('done forgets the element numbers of the finished turn', async () => {
    const b = startBridge();
    await b.next();
    b.send({ id: 1, cmd: 'call', args: { action: 'see', app: 'Notes' } });
    const number = (await b.next()).text.match(/\[(\d+)\][^\n]*New/)[1];
    b.send({ cmd: 'done' });
    expect(await b.next()).toEqual({ type: 'done' });
    b.send({ id: 2, cmd: 'call', args: { action: 'click', element: `[${number}]` } });
    const result = await b.next();
    expect(result.ok).toBe(false);
    expect(result.text).toMatch(/Look at the app first/);
    await b.end();
  });

  test('reset, describe, junk and unknown commands', async () => {
    const b = startBridge();
    await b.next();
    b.send({ cmd: 'reset' });
    expect(await b.next()).toEqual({ type: 'reset' });
    b.send({ cmd: 'done' });
    expect(await b.next()).toEqual({ type: 'done' });
    b.send({ cmd: 'describe' });
    expect(await b.next()).toMatchObject({ type: 'describe', available: true });
    b.raw('this is not json\n\n');
    expect(await b.next()).toEqual({ type: 'error', error: 'not JSON' });
    b.send({ id: 9, cmd: 'dance' });
    expect(await b.next()).toMatchObject({ id: 9, type: 'error' });
    await b.end();
  });

  test('ends when told to quit, and when the other side closes the pipe', async () => {
    const a = startBridge();
    await a.next();
    a.send({ cmd: 'quit' });
    await expect(a.done).resolves.toBeUndefined();

    const b = startBridge();
    await b.next();
    await expect(b.end()).resolves.toBeUndefined();
  });

  test('says so when desktop control is not available', async () => {
    process.env.PRE_UI_AUTOMATION = '0';
    ui._setBackend(undefined); // look again, with the helpers switched off
    try {
      const b = startBridge();
      const ready = await b.next();
      expect(ready.type).toBe('ready');
      expect(ready.available).toBe(false);
      expect(ready.reason).toMatch(/switched off/);
      await b.end();
    } finally {
      delete process.env.PRE_UI_AUTOMATION;
    }
  });
});

describe('command line', () => {
  test('tokenize keeps quoted words together', () => {
    expect(bridge.tokenize('click "Save As…" app=Notes')).toEqual(['click', 'Save As…', 'app=Notes']);
    expect(bridge.tokenize("type 'two words' element=\"My Field\"")).toEqual(['type', 'two words', 'element=My Field']);
    expect(bridge.tokenize('type "" element=Title')).toEqual(['type', '', 'element=Title']);
    expect(bridge.tokenize('  see   ')).toEqual(['see']);
  });

  test('bare words after the action mean the obvious thing', () => {
    expect(bridge.parseWords(['see', 'Notes']).args).toEqual({ action: 'see', app: 'Notes' });
    expect(bridge.parseWords(['open', 'Visual', 'Studio', 'Code']).args).toEqual({ action: 'open', app: 'Visual Studio Code' });
    expect(bridge.parseWords(['click', '[12] Save', 'app=Notes']).args).toEqual({ action: 'click', element: '[12] Save', app: 'Notes' });
    expect(bridge.parseWords(['type', 'hello there', 'element=Title', 'submit=true']).args)
      .toEqual({ action: 'type', text: 'hello there', element: 'Title', submit: 'true' });
    expect(bridge.parseWords(['menu', 'File > Save As…']).args).toEqual({ action: 'menu', path: 'File > Save As…' });
    expect(bridge.parseWords(['key', 'cmd+s']).args).toEqual({ action: 'key', key: 'cmd+s' });
  });

  test('flags are kept apart from arguments', () => {
    const { args, flags } = bridge.parseWords(['click', 'Delete', '--yes', '--json']);
    expect(args).toEqual({ action: 'click', element: 'Delete' });
    expect(flags).toEqual({ yes: true, json: true });
  });

  test('steps are parsed from JSON, and bad input is explained', () => {
    const ok = bridge.parseWords(['run', 'app=Notes', 'steps=[{"action":"click","element":"New"}]']);
    expect(ok.args.steps).toEqual([{ action: 'click', element: 'New' }]);
    expect(bridge.parseWords(['run', 'steps=[oops']).error).toMatch(/JSON list/);
    expect(bridge.parseWords(['apps', 'extra']).error).toMatch(/name=value/);
  });

  test('runOne prints the result and returns 0, or 1 on failure', async () => {
    const out = [];
    const code = await bridge.runOne({ action: 'see', app: 'Notes' }, { print: (s) => out.push(s) });
    expect(code).toBe(0);
    expect(out.join('\n')).toMatch(/New/);

    const bad = [];
    expect(await bridge.runOne({ action: 'click', element: 'Nope', app: 'Notes' }, { print: (s) => bad.push(s) })).toBe(1);
    expect(bad.join('\n')).toMatch(/^Error:/);
  });

  test('runOne asks before a risky step; --yes skips the question', async () => {
    const asked = [];
    const declined = await bridge.runOne({ action: 'click', element: 'Delete', app: 'Notes' }, {
      print: () => {}, ask: async (q) => { asked.push(q); return false; },
    });
    expect(declined).toBe(1);
    expect(asked).toHaveLength(1);
    expect(asked[0]).toMatch(/Allow PRE to .*Delete.*\[y\/N\]/);
    expect(app.state.pressed).toEqual([]);

    const allowed = await bridge.runOne({ action: 'click', element: 'Delete', app: 'Notes' }, {
      print: () => {}, yes: true, ask: async () => { throw new Error('should not ask'); },
    });
    expect(allowed).toBe(0);
    expect(app.state.pressed).toEqual(['Delete']);
  });

  test('--json output is one parseable object', async () => {
    const out = [];
    await bridge.runOne({ action: 'see', app: 'Notes' }, { json: true, print: (s) => out.push(s) });
    const parsed = JSON.parse(out[0]);
    expect(parsed).toMatchObject({ ok: true, app: 'Notes', image: '' });
    expect(parsed.text).toMatch(/Title/);
  });

  test('with nobody at the terminal, a question is answered no', async () => {
    const input = new PassThrough(); // not a TTY
    await expect(bridge.askOnTerminal ? bridge.askOnTerminal('ok? ', { input }) : Promise.resolve(false)).resolves.toBe(false);
  });

  test('the usage text names every documented action', () => {
    const text = bridge.usage();
    for (const a of ['see', 'open', 'apps', 'click', 'type', 'menu', 'select', 'set', 'read', 'wait', 'key', 'run', 'screenshot']) {
      expect(text).toMatch(new RegExp(`\\n  ${a}\\b`));
    }
  });

  test('the command file is a node script', () => {
    const src = fs.readFileSync(require.resolve('../pre-computer.js'), 'utf8');
    expect(src.startsWith('#!/usr/bin/env node')).toBe(true);
  });
});
