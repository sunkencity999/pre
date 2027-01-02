// Computer tool — element-level actions, driven against a fake application.
//
// The accessibility helper is replaced by an in-memory app, and
// PRE_COMPUTER_DRY_INPUT keeps the real pointer, keyboard and screen out of
// it, so these run the same on macOS, Windows and Linux.

process.env.PRE_COMPUTER_DRY_INPUT = '1';
process.env.PRE_COMPUTER_NO_FOCUS = '1';
process.env.PRE_COMPUTER_PREVIEW = '0';

const ui = require('../src/tools/ui-automation');
const computer = require('../src/tools/computer');

// ── A small fake app ────────────────────────────────────────────────────────

function makeApp() {
  const state = {
    title: 'Groceries',
    pinned: false,
    folder: 'Inbox',
    folderOpen: false,
    dialog: false,
    deleted: false,
    banner: false,
    cursor: { x: 500, y: 500 },
    calls: [],
    staleOnce: false,
    late: null, // label that appears after N snapshots
    lateIn: 0,
  };

  function elements() {
    if (state.dialog) {
      return [
        { p: 'w/0', k: 'text', r: 'AXStaticText', n: 'Delete this note?' },
        { p: 'w/1', k: 'button', r: 'AXButton', n: 'Cancel' },
        { p: 'w/2', k: 'button', r: 'AXButton', n: 'Delete' },
      ];
    }
    const list = [];
    if (state.banner) list.push({ p: 'w/b', k: 'text', r: 'AXStaticText', n: 'Saved' });
    list.push(
      { p: 'w/0', k: 'button', r: 'AXButton', n: 'New' },
      { p: 'w/1', k: 'field', r: 'AXTextField', n: 'Title', v: state.title },
      { p: 'w/2', k: 'checkbox', r: 'AXCheckBox', n: 'Pinned', c: state.pinned },
      { p: 'w/3', k: 'combo', r: 'AXPopUpButton', n: 'Folder', v: state.folder },
    );
    if (state.folderOpen) {
      list.push(
        { p: 'w/3.0', k: 'menuitem', r: 'AXMenuItem', n: 'Inbox' },
        { p: 'w/3.1', k: 'menuitem', r: 'AXMenuItem', n: 'Work' },
      );
    }
    list.push(
      { p: 'w/4', k: 'secure', r: 'AXSecureTextField', n: 'Passcode' },
      { p: 'w/5', k: 'button', r: 'AXButton', n: 'Delete' },
      { p: 'w/6', k: 'button', r: 'AXButton', n: 'Sync', e: false },
      { p: 'w/7', k: 'button', r: 'AXButton', n: '3' },
      { p: 'w/8', k: 'text', r: 'AXStaticText', n: state.deleted ? 'No notes' : '1 note' },
    );
    if (state.late && state.lateIn <= 0) list.push({ p: 'w/9', k: 'text', r: 'AXStaticText', n: state.late });
    return list.map((e) => ({ e: true, ...e }));
  }

  function find(req) {
    const all = elements();
    const exact = all.find((e) => e.p === req.path && e.r === req.role && (e.n || '') === (req.name || ''));
    if (exact) return { el: exact, exact: true };
    const moved = all.find((e) => e.r === req.role && (e.n || '') === (req.name || ''));
    return moved ? { el: moved, exact: false } : null;
  }

  async function run(req) {
    state.calls.push(req);
    switch (req.cmd) {
      case 'mouse':
        return req.op === 'cursor' ? { ok: true, x: state.cursor.x, y: state.cursor.y } : { ok: true };
      case 'key':
        if (req.key === 'escape') state.folderOpen = false;
        return { ok: true, key: req.key };
      case 'activate':
        return { ok: true };
      case 'apps':
        return { ok: true, front: 'Finder', apps: [{ name: 'Notes', pid: 4242, windows: ['Notes'] }, { name: 'Finder', pid: 1, active: true, windows: [] }] };
      case 'snapshot': {
        if (req.app && !/^notes$/i.test(req.app)) {
          return { ok: false, code: 'no_app', error: `No running app matches "${req.app}".`, running: ['Notes', 'Finder'] };
        }
        if (state.late) state.lateIn -= 1;
        return {
          ok: true,
          app: { name: 'Notes', pid: 4242 },
          window: { title: state.changedTitle || (state.dialog ? 'Confirm' : 'Notes'), index: 0, frame: [100, 100, 800, 600] },
          windows: state.dialog ? ['Confirm', 'Notes'] : ['Notes'],
          menus: ['File', 'Edit'],
          root: 'window',
          frames: false, // no pointer fallback in tests
          elements: elements(),
        };
      }
      case 'act': {
        if (state.staleOnce) { state.staleOnce = false; state.changedTitle=state.afterStale; return { ok: false, code: 'stale', error: 'gone' }; }
        const hit = find(req);
        if (!hit) return { ok: false, code: 'stale', error: 'gone' };
        const { el } = hit;
        if (req.action === 'info') return { ok: true, did: 'info', value: el.k === 'secure' ? undefined : (el.v || ''), exact: hit.exact };
        if (req.action === 'toggle') {
          if (el.n !== 'Pinned') return { ok: false, code: 'no_action', error: 'cannot toggle' };
          if (req.value !== undefined && req.value === state.pinned) return { ok: true, did: 'already' };
          state.pinned = req.value === undefined ? !state.pinned : req.value;
          return { ok: true, did: 'toggle' };
        }
        if (req.action === 'press') {
          if (el.e === false) return { ok: false, code: 'disabled', error: 'That control is disabled.' };
          if (el.n === 'Folder') { state.folderOpen = !state.folderOpen; return { ok: true, did: 'press' }; }
          if (el.k === 'menuitem') { state.folder = el.n; state.folderOpen = false; return { ok: true, did: 'press' }; }
          if (el.n === 'Delete' && !state.dialog) { state.dialog = true; return { ok: true, did: 'press' }; }
          if (el.n === 'Delete' && state.dialog) { state.dialog = false; state.deleted = true; return { ok: true, did: 'press' }; }
          if (el.n === 'Cancel') { state.dialog = false; return { ok: true, did: 'press' }; }
          if (el.n === 'New') { state.title = ''; state.banner = true; return { ok: true, did: 'press' }; }
          return { ok: true, did: 'press' };
        }
        return { ok: false, code: 'no_action', error: `no ${req.action}` };
      }
      case 'fill': {
        const hit = find(req);
        if (!hit) return { ok: false, code: 'stale', error: 'gone' };
        if (hit.el.k !== 'field' && hit.el.k !== 'secure') return { ok: false, code: 'no_action', error: 'not a field' };
        if (hit.el.k === 'field') state.title = (req.clear === false ? state.title : '') + req.text;
        return { ok: true, did: 'typed', value: hit.el.k === 'secure' ? undefined : state.title, submitted: true };
      }
      case 'menu': {
        const menus = { File: ['New', 'Save As…', 'Delete Note', 'Print (disabled)'], Edit: ['Copy', 'Paste'] };
        const path = req.path || [];
        if (!path.length) return { ok: true, menus: Object.keys(menus) };
        const top = Object.keys(menus).find((m) => m.toLowerCase() === path[0].toLowerCase());
        if (!top) return { ok: false, code: 'no_item', error: `No menu item "${path[0]}" in the menu bar.`, available: Object.keys(menus) };
        if (path.length === 1) return { ok: true, did: 'list', items: menus[top] };
        const item = menus[top].find((i) => ui.norm(i) === ui.norm(path[1]));
        if (!item) return { ok: false, code: 'no_item', error: `No menu item "${path[1]}" in ${top}.`, available: menus[top] };
        if (item === 'New') state.title = '';
        return { ok: true, did: 'press', item };
      }
      default:
        return { ok: false, code: 'bad_request', error: `unknown ${req.cmd}` };
    }
  }

  return { state, run };
}

let app;
const text = (out) => {
  try { return JSON.parse(out).text; } catch { return out; }
};
const callsOf = (cmd) => app.state.calls.filter((c) => c.cmd === cmd);

beforeEach(() => {
  app = makeApp();
  ui._setBackend({ kind: 'custom', run: app.run });
  computer.restoreFocus();   // drop any target and snapshot from the previous test
  computer.resetSafety();
  computer._dryLog.length = 0;
});

afterAll(() => {
  ui._setBackend(undefined);
});

describe('looking', () => {
  test('see lists numbered elements for the named app', async () => {
    const out = text(await computer.computerUse({ action: 'see', app: 'Notes' }));
    expect(out).toContain('Notes — window "Notes"');
    expect(out).toContain('Menu bar: File, Edit');
    expect(out).toMatch(/\[1\] button "New"/);
    expect(out).toMatch(/\[2\] field "Title" = "Groceries"/);
    expect(out).toContain('secure "Passcode" = (hidden)');
  });

  test('aliases such as look and inspect work', async () => {
    expect(text(await computer.computerUse({ action: 'look', app: 'Notes' }))).toContain('button "New"');
  });

  test('an app that is not running names what is', async () => {
    const out = await computer.computerUse({ action: 'see', app: 'Pages' });
    expect(out).toMatch(/^Error:/);
    expect(out).toContain('Running: Notes, Finder');
    expect(out).toContain('action=open');
  });

  test('apps lists running apps', async () => {
    const out = text(await computer.computerUse({ action: 'apps' }));
    expect(out).toContain('- Notes — "Notes"');
    expect(out).toContain('- Finder (frontmost)');
  });

  test('read returns the window text without element numbers', async () => {
    await computer.computerUse({ action: 'see', app: 'Notes' });
    const out = text(await computer.computerUse({ action: 'read' }));
    expect(out).toContain('Title: Groceries');
    expect(out).toContain('1 note');
    expect(out).not.toMatch(/\[\d+\]/);
  });

  test('read refuses a password field', async () => {
    await computer.computerUse({ action: 'see', app: 'Notes' });
    expect(await computer.computerUse({ action: 'read', element: 'Passcode' })).toMatch(/cannot be read/);
  });
});

describe('acting on elements', () => {
  beforeEach(async () => {
    await computer.computerUse({ action: 'see', app: 'Notes' });
    app.state.calls.length = 0;
  });

  test('click by label presses that element and reports what changed', async () => {
    const out = text(await computer.computerUse({ action: 'click', element: 'New' }));
    const act = callsOf('act')[0];
    expect(act).toMatchObject({ action: 'press', path: 'w/0', role: 'AXButton', name: 'New', pid: 4242 });
    expect(out).toContain('Clicked button "New".');
    expect(out).toContain('Changes:');
    expect(out).toMatch(/~ \[2\] field "Title"/);
    expect(out).toMatch(/\+ \[\d+\] text "Saved"/);
  });

  test('click by bracketed number', async () => {
    const out = text(await computer.computerUse({ action: 'click', element: '[1]' }));
    expect(out).toContain('Clicked button "New".');
  });

  test('a bare number that is also a label is not guessed', async () => {
    const out = await computer.computerUse({ action: 'click', element: '3' });
    expect(out).toMatch(/^Error:.*ambiguous/);
    expect(callsOf('act')).toHaveLength(0);
  });

  test('a disabled control is not pressed', async () => {
    const out = await computer.computerUse({ action: 'click', element: 'Sync' });
    expect(out).toMatch(/^Error:.*disabled/);
    expect(callsOf('act')).toHaveLength(0);
  });

  test('type fills the field and reads it back', async () => {
    const out = text(await computer.computerUse({ action: 'type', element: 'Title', text: 'Packing list' }));
    expect(callsOf('fill')[0]).toMatchObject({ text: 'Packing list', clear: true, submit: false, name: 'Title' });
    expect(app.state.title).toBe('Packing list');
    expect(out).toContain('Typed "Packing list" into field "Title".');
    expect(out).toContain('= "Packing list"');
  });

  test('type with clear:false appends', async () => {
    await computer.computerUse({ action: 'type', element: 'Title', text: ' (old)', clear: false });
    expect(app.state.title).toBe('Groceries (old)');
  });

  test('typing into something that is not a text field is refused, not clicked', async () => {
    const out = await computer.computerUse({ action: 'type', element: 'New', text: 'x' });
    expect(out).toMatch(/^Error:.*not a text field/);
    expect(out).toContain('field "Title"');
    expect(callsOf('act')).toHaveLength(0);
    expect(computer._dryLog).toHaveLength(0);
  });

  test('set turns a checkbox on, and notices when it already is', async () => {
    expect(text(await computer.computerUse({ action: 'set', element: 'Pinned', value: 'true' }))).toContain('Turned on checkbox "Pinned".');
    expect(app.state.pinned).toBe(true);
    expect(text(await computer.computerUse({ action: 'set', element: 'Pinned', value: true }))).toContain('was already on');
    expect(text(await computer.computerUse({ action: 'uncheck', element: 'Pinned' }))).toContain('Turned off');
    expect(app.state.pinned).toBe(false);
  });

  test('select opens a pop-up and picks the option', async () => {
    const out = text(await computer.computerUse({ action: 'select', element: 'Folder', option: 'Work' }));
    expect(app.state.folder).toBe('Work');
    expect(app.state.folderOpen).toBe(false);
    expect(out).toContain('Chose "Work" in combo "Folder".');
  });

  test('select reports the options when the one asked for is missing, and closes the pop-up', async () => {
    const out = await computer.computerUse({ action: 'select', element: 'Folder', option: 'Archive' });
    expect(out).toMatch(/^Error:.*no option "Archive"/);
    expect(out).toContain('"Inbox", "Work"');
    expect(app.state.folder).toBe('Inbox');
  });

  test('an element that moved is found again by label', async () => {
    app.state.staleOnce = true;
    const out = text(await computer.computerUse({ action: 'click', element: 'New' }));
    expect(out).toContain('Clicked button "New".');
    expect(callsOf('act').length).toBe(2);
  });

  test('a stale target never follows the same label into a new window', async () => {
    app.state.staleOnce = true;
    app.state.afterStale = 'Another document';
    const out = text(await computer.computerUse({action:'click',element:'New'}));
    expect(out).toMatch(/Error:/);
    expect(callsOf('act')).toHaveLength(1);
  });

  test('unknown labels say so and do nothing', async () => {
    const out = await computer.computerUse({ action: 'click', element: 'Zebra' });
    expect(out).toMatch(/^Error: No element labelled "Zebra"/);
    expect(callsOf('act')).toHaveLength(0);
  });
});

describe('menus', () => {
  beforeEach(async () => {
    await computer.computerUse({ action: 'see', app: 'Notes' });
    app.state.calls.length = 0;
  });

  test('no path lists the menus; one name lists its items', async () => {
    expect(text(await computer.computerUse({ action: 'menu' }))).toBe('Menus: File, Edit');
    expect(text(await computer.computerUse({ action: 'menu', path: 'File' }))).toContain('Items in File: New, Save As…');
  });

  test('a path is split and sent to the helper', async () => {
    const out = text(await computer.computerUse({ action: 'menu', path: 'file > save as...' }));
    expect(callsOf('menu')[0].path).toEqual(['file', 'save as...']);
    expect(out).toContain('Chose file > Save As….');
  });

  test('a missing item lists what is available', async () => {
    const out = await computer.computerUse({ action: 'menu', path: 'File > Export' });
    expect(out).toMatch(/^Error: No menu item "Export" in File\. Available: New, Save As…/);
  });
});

describe('confirmation of risky steps', () => {
  beforeEach(async () => {
    await computer.computerUse({ action: 'see', app: 'Notes' });
    app.state.calls.length = 0;
  });

  test('pressing Delete asks first and does nothing when declined', async () => {
    const asked = [];
    const out = await computer.computerUse({ action: 'click', element: 'Delete' }, { confirm: async (d) => { asked.push(d); return false; } });
    expect(asked).toHaveLength(1);
    expect(asked[0].summary).toContain('button "Delete"');
    expect(asked[0].app).toBe('Notes');
    expect(out).toMatch(/^Error: The user did not approve/);
    expect(callsOf('act')).toHaveLength(0);
    expect(app.state.dialog).toBe(false);
  });

  test('approved steps run', async () => {
    const out = text(await computer.computerUse({ action: 'click', element: 'Delete' }, { confirm: async () => true }));
    expect(app.state.dialog).toBe(true);
    expect(out).toContain('The view changed');
    expect(out).toContain('window "Confirm"');
  });

  test('typing into a password field asks first and never echoes the text', async () => {
    const asked = [];
    const out = text(await computer.computerUse({ action: 'type', element: 'Passcode', text: 'hunter2' }, { confirm: async (d) => { asked.push(d); return true; } }));
    expect(asked[0].reason).toMatch(/password field/);
    expect(out).toContain('(hidden text)');
    expect(out).not.toContain('hunter2');
  });

  test('a risky menu item asks first', async () => {
    const asked = [];
    await computer.computerUse({ action: 'menu', path: 'File > Delete Note' }, { confirm: async (d) => { asked.push(d); return false; } });
    expect(asked).toHaveLength(1);
    expect(callsOf('menu')).toHaveLength(0);
  });

  test('ordinary steps never ask', async () => {
    const asked = [];
    const confirm = async (d) => { asked.push(d); return true; };
    await computer.computerUse({ action: 'click', element: 'New' }, { confirm });
    await computer.computerUse({ action: 'type', element: 'Title', text: 'x' }, { confirm });
    await computer.computerUse({ action: 'menu', path: 'Edit > Copy' }, { confirm });
    expect(asked).toHaveLength(0);
  });
});

describe('batches', () => {
  beforeEach(async () => {
    await computer.computerUse({ action: 'see', app: 'Notes' });
    app.state.calls.length = 0;
  });

  test('run does the steps in order and reports the result once', async () => {
    const out = text(await computer.computerUse({
      action: 'run',
      steps: [
        { action: 'click', element: 'New' },
        { action: 'type', element: 'Title', text: 'Trip' },
        { action: 'set', element: 'Pinned', value: true },
      ],
    }));
    expect(out).toContain('1. Clicked button "New".');
    expect(out).toContain('2. Typed "Trip" into field "Title".');
    expect(out).toContain('3. Turned on checkbox "Pinned".');
    expect(out).toContain('Changes:');
    expect(app.state).toMatchObject({ title: 'Trip', pinned: true });
  });

  test('steps may be passed as a JSON string', async () => {
    const out = text(await computer.computerUse({ action: 'run', steps: JSON.stringify([{ action: 'click', element: 'New' }]) }));
    expect(out).toContain('1. Clicked button "New".');
  });

  test('run stops at the first failure and says what was skipped', async () => {
    const out = text(await computer.computerUse({
      action: 'run',
      steps: [
        { action: 'click', element: 'New' },
        { action: 'click', element: 'Zebra' },
        { action: 'type', element: 'Title', text: 'never typed' },
      ],
    }));
    expect(out).toContain('2. Error: No element labelled "Zebra"');
    expect(out).toContain('Stopped at step 2; the remaining 1 step(s) were not run.');
    expect(app.state.title).toBe('');
  });

  test('a declined confirmation stops the batch', async () => {
    const out = text(await computer.computerUse({
      action: 'run',
      steps: [{ action: 'click', element: 'Delete' }, { action: 'click', element: 'New' }],
    }, { confirm: async () => false }));
    expect(out).toContain('1. Error: The user did not approve');
    expect(app.state.dialog).toBe(false);
    expect(app.state.banner).toBe(false);
  });

  test('Stop ends a batch between steps', async () => {
    const controller = new AbortController();
    controller.abort();
    const out = text(await computer.computerUse({ action: 'run', steps: [{ action: 'click', element: 'New' }] }, { signal: controller.signal }));
    expect(out).toContain('Stopped by the user');
    expect(app.state.banner).toBe(false);
  });

  test('run rejects nesting and oversized batches', async () => {
    expect(text(await computer.computerUse({ action: 'run', steps: [{ action: 'run', steps: [] }] }))).toContain('cannot be nested');
    const many = Array.from({ length: 16 }, () => ({ action: 'click', element: 'New' }));
    expect(await computer.computerUse({ action: 'run', steps: many })).toMatch(/^Error: too many steps/);
    expect(await computer.computerUse({ action: 'run' })).toMatch(/^Error: steps required/);
  });
});

describe('waiting', () => {
  test('wait returns as soon as the label appears', async () => {
    await computer.computerUse({ action: 'see', app: 'Notes' });
    app.state.late = 'Export complete';
    app.state.lateIn = 2;
    const out = text(await computer.computerUse({ action: 'wait', text: 'Export complete', seconds: 5 }));
    expect(out).toMatch(/"Export complete" appeared after/);
  });

  test('wait reports a timeout without failing the run', async () => {
    await computer.computerUse({ action: 'see', app: 'Notes' });
    const out = text(await computer.computerUse({ action: 'wait', text: 'Never', seconds: 0.3 }));
    expect(out).toMatch(/Timed out.*did not appear/);
  });
});

describe('safety rails', () => {
  test('element numbers need a look first', async () => {
    const out = await computer.computerUse({ action: 'click', element: '[4]' });
    expect(out).toMatch(/^Error: Element numbers come from action=see/);
    expect(callsOf('act')).toHaveLength(0);
  });

  test('a label needs an app to look in', async () => {
    const out = await computer.computerUse({ action: 'click', element: 'Send' });
    expect(out).toMatch(/^Error: Say which app first/);
    expect(callsOf('snapshot')).toHaveLength(0);
  });

  test('numbers do not carry over once the run has ended', async () => {
    await computer.computerUse({ action: 'see', app: 'Notes' });
    computer.restoreFocus();
    expect(await computer.computerUse({ action: 'click', element: '[1]' })).toMatch(/^Error: Element numbers come from/);
  });

  test('the corner failsafe halts everything until the next user message', async () => {
    await computer.computerUse({ action: 'see', app: 'Notes' });
    app.state.cursor = { x: 0, y: 0 };
    await new Promise((r) => setTimeout(r, 2600)); // past the cursor re-check interval
    const halted = await computer.computerUse({ action: 'click', element: 'New' });
    expect(halted).toMatch(/halted by the user/);
    expect(app.state.banner).toBe(false);
    app.state.cursor = { x: 400, y: 400 };
    expect(await computer.computerUse({ action: 'see' })).toMatch(/halted by the user/);
    computer.resetSafety();
    expect(text(await computer.computerUse({ action: 'see', app: 'Notes' }))).toContain('button "New"');
  });

  test('recordableArgs gives a replayable step with a label instead of a number', async () => {
    await computer.computerUse({ action: 'see', app: 'Notes' });
    await computer.computerUse({ action: 'click', element: '[1]' });
    expect(computer.recordableArgs({ action: 'click', element: '[1]' })).toEqual({ action: 'click', element: 'button:New' });
  });

  test('the original contract still holds', async () => {
    const out = await computer.computerUse({});
    expect(out).toContain('Error');
    expect(out).toContain('action required');
    expect(await computer.computerUse({ action: 'frobnicate' })).toMatch(/unknown computer action/);
  });
});
