// Element-level desktop control — platform-independent logic.
// No helper process is started: these cover numbering, the text outline,
// change summaries, element lookup and the risk policy.

const ui = require('../src/tools/ui-automation');

function snap(elements, extra = {}) {
  const s = {
    ok: true,
    app: { name: 'Notes', pid: 4242 },
    window: { title: 'Notes', index: 0, frame: [100, 100, 800, 600] },
    windows: ['Notes'],
    menus: ['File', 'Edit'],
    root: 'window',
    elements: elements.map((e) => ({ r: `AX${e.k}`, e: true, ...e })),
    ...extra,
  };
  return s;
}

const BASE = [
  { p: 'w/0', k: 'button', n: 'New' },
  { p: 'w/1', k: 'field', n: 'Title', v: 'Groceries' },
  { p: 'w/2', k: 'checkbox', n: 'Pinned', c: false },
  { p: 'w/3', k: 'text', n: '3 notes' },
  { p: 'w/4', k: 'button', n: 'Delete' },
];

describe('RefTable — stable element numbers', () => {
  test('numbers start at 1 in document order', () => {
    const table = new ui.RefTable();
    const s = snap(BASE);
    table.assign(s);
    expect(s.elements.map((e) => e.num)).toEqual([1, 2, 3, 4, 5]);
  });

  test('a labelled control keeps its number when the layout shifts', () => {
    const table = new ui.RefTable();
    const first = snap(BASE);
    table.assign(first);
    // A banner is inserted at the top: every path moves down by one.
    const second = snap([
      { p: 'w/0', k: 'text', n: 'Saved' },
      { p: 'w/1', k: 'button', n: 'New' },
      { p: 'w/2', k: 'field', n: 'Title', v: 'Groceries' },
      { p: 'w/3', k: 'checkbox', n: 'Pinned', c: false },
      { p: 'w/5', k: 'button', n: 'Delete' },
    ]);
    table.assign(second);
    const byName = Object.fromEntries(second.elements.map((e) => [e.n, e.num]));
    expect(byName.New).toBe(1);
    expect(byName.Title).toBe(2);
    expect(byName.Pinned).toBe(3);
    expect(byName.Delete).toBe(5);
  });

  test('a caption keeps its number when its wording changes', () => {
    const table = new ui.RefTable();
    const first = snap(BASE);
    table.assign(first);
    const second = snap(BASE.map((e) => (e.k === 'text' ? { ...e, n: '4 notes' } : e)));
    table.assign(second);
    expect(second.elements.find((e) => e.k === 'text').num).toBe(4);
  });

  test('controls sharing a label get separate numbers', () => {
    const table = new ui.RefTable();
    const s = snap([
      { p: 'w/0.0', k: 'button', n: 'Remove' },
      { p: 'w/1.0', k: 'button', n: 'Remove' },
    ]);
    table.assign(s);
    expect(s.elements[0].num).not.toBe(s.elements[1].num);
  });

  test('numbering restarts for a different app', () => {
    const table = new ui.RefTable();
    table.assign(snap(BASE));
    const other = snap([{ p: 'w/0', k: 'button', n: 'Other' }], { app: { name: 'Mail', pid: 7 } });
    expect(table.assign(other)).toBe(true);
    expect(other.elements[0].num).toBe(1);
  });
});

describe('formatOutline', () => {
  test('lists header, menus and numbered elements with state', () => {
    const s = snap(BASE.concat([{ p: 'w/5', k: 'secure', n: 'Password', v: 'hunter2' }, { p: 'w/6', k: 'button', n: 'Sync', e: false }]));
    new ui.RefTable().assign(s);
    const text = ui.formatOutline(s);
    expect(text).toContain('Notes — window "Notes"');
    expect(text).toContain('Menu bar: File, Edit');
    expect(text).toContain('[1] button "New"');
    expect(text).toContain('[2] field "Title" = "Groceries"');
    expect(text).toContain('[3] checkbox "Pinned" (unchecked)');
    expect(text).toContain('(disabled)');
  });

  test('never prints the value of a password field', () => {
    const s = snap([{ p: 'w/0', k: 'secure', n: 'Password', v: 'hunter2' }]);
    new ui.RefTable().assign(s);
    const text = ui.formatOutline(s);
    expect(text).not.toContain('hunter2');
    expect(text).toContain('(hidden)');
  });

  test('indents elements under a listed ancestor', () => {
    const s = snap([
      { p: 'w/0', k: 'row', n: 'Inbox' },
      { p: 'w/0.0', k: 'text', n: '12 unread' },
      { p: 'w/1', k: 'row', n: 'Sent' },
    ]);
    new ui.RefTable().assign(s);
    const lines = ui.formatOutline(s).split('\n');
    expect(lines.find((l) => l.includes('12 unread'))).toMatch(/^ {2}\[2\]/);
    expect(lines.find((l) => l.includes('"Sent"'))).toMatch(/^\[3\]/);
  });

  test('filter keeps matching kinds or labels', () => {
    const s = snap(BASE);
    new ui.RefTable().assign(s);
    const buttons = ui.formatOutline(s, { filter: 'button' });
    expect(buttons).toContain('"New"');
    expect(buttons).not.toContain('"Title"');
    const byLabel = ui.formatOutline(s, { filter: 'pinn' });
    expect(byLabel).toContain('"Pinned"');
    expect(byLabel).not.toContain('"New"');
    expect(ui.formatOutline(s, { filter: 'zzz' })).toContain('No element matches');
  });

  test('says when more elements exist than are shown', () => {
    const many = Array.from({ length: 12 }, (_, i) => ({ p: `w/${i}`, k: 'button', n: `B${i}` }));
    const s = snap(many);
    new ui.RefTable().assign(s);
    expect(ui.formatOutline(s, { limit: 5 })).toContain('7 more not shown');
  });

  test('an app with no window says so', () => {
    const s = snap([], { root: 'none', window: null, windows: [] });
    expect(ui.formatOutline(s)).toContain('no window is open');
  });
});

describe('diffSnapshots / formatChanges', () => {
  function pair(mutate) {
    const table = new ui.RefTable();
    const before = snap(BASE);
    table.assign(before);
    const after = snap(mutate(BASE.map((e) => ({ ...e }))));
    table.assign(after);
    return { before, after };
  }

  test('reports nothing when nothing changed', () => {
    const { before, after } = pair((els) => els);
    expect(ui.diffSnapshots(before, after).total).toBe(0);
    expect(ui.formatChanges(before, after)).toMatch(/No change/);
  });

  test('reports changed, added and removed elements', () => {
    const { before, after } = pair((els) => {
      els[1].v = 'Shopping';
      els[2].c = true;
      els.pop();
      els.push({ p: 'w/9', k: 'button', n: 'Undo' });
      return els;
    });
    const text = ui.formatChanges(before, after);
    expect(text).toContain('Changes:');
    expect(text).toContain('~ [2] field "Title" = "Shopping"');
    expect(text).toContain('~ [3] checkbox "Pinned" (checked)');
    expect(text).toContain('+ [6] button "Undo"');
    expect(text).toContain('- [5] button "Delete"');
  });

  test('a different window gives the full outline', () => {
    const table = new ui.RefTable();
    const before = snap(BASE);
    table.assign(before);
    const after = snap([{ p: 'w/0', k: 'button', n: 'Save' }], { window: { title: 'Save As', index: 0, frame: [0, 0, 400, 300] } });
    table.assign(after);
    const text = ui.formatChanges(before, after);
    expect(text).toContain('The view changed');
    expect(text).toContain('window "Save As"');
    expect(text).toContain('button "Save"');
  });
});

describe('findElement', () => {
  const s = snap(BASE.concat([
    { p: 'w/5', k: 'text', n: 'Delete' },
    { p: 'w/6', k: 'button', n: 'Save' },
    { p: 'w/7', k: 'button', n: 'Save As…' },
    { p: 'w/8', k: 'button', n: '2' },
  ]));
  new ui.RefTable().assign(s);

  test('by bracketed number', () => {
    expect(ui.findElement(s, '[2]').el.n).toBe('Title');
    expect(ui.findElement(s, '#2').el.n).toBe('Title');
  });

  test('a number that left the screen is an error, not a guess', () => {
    expect(ui.findElement(s, '[99]').error).toMatch(/not on screen/);
  });

  describe('a number together with its label', () => {
    const num = (label) => s.elements.find((e) => e.n === label).num;

    test('agreeing forms resolve to that element', () => {
      const save = num('Save');
      for (const ref of [`[${save}] Save`, `[${save}] button "Save"`, `[${save}] "save"`, `[${save}] button:Save`]) {
        expect(ui.findElement(s, ref).el.n).toBe('Save');
      }
      // a value shown after the label, as the outline prints it, is ignored
      expect(ui.findElement(s, `[${num('Title')}] field "Title" = "Hello"`).el.n).toBe('Title');
    });

    test('a number that points at something else is refused, naming the right one', () => {
      const r = ui.findElement(s, `[${num('Save')}] 2`);
      expect(r.el).toBeUndefined();
      expect(r.error).toMatch(/is button "Save", not "2"/);
      expect(r.error).toContain(`[${num('2')}]`);
    });

    test('a number that left the screen, with a label that is still there', () => {
      const r = ui.findElement(s, '[99] Save');
      expect(r.error).toMatch(/not on screen, not "Save"/);
      expect(r.error).toContain(`[${num('Save')}]`);
    });

    test('words that match nothing are treated as a loose description', () => {
      expect(ui.findElement(s, `[${num('Save')}] the blue one`).el.n).toBe('Save');
      expect(ui.findElement(s, '[99] the blue one').error).toMatch(/not on screen/);
    });
  });

  test('by label, ignoring case, trailing dots and colons', () => {
    expect(ui.findElement(s, 'new').el.n).toBe('New');
    expect(ui.findElement(s, 'Save As...').el.n).toBe('Save As…');
    expect(ui.findElement(s, 'Title:').el.n).toBe('Title');
  });

  test('exact match wins over a longer label', () => {
    expect(ui.findElement(s, 'Save').el.n).toBe('Save');
  });

  test('prefers a control over a caption with the same text', () => {
    expect(ui.findElement(s, 'Delete').el.k).toBe('button');
  });

  test('kind:label narrows the search', () => {
    expect(ui.findElement(s, 'text:Delete').el.k).toBe('text');
    expect(ui.findElement(s, 'button:Pinned').error).toBeTruthy();
  });

  test('a bare number that is also a label is reported as ambiguous', () => {
    const hit = ui.findElement(s, '2');
    expect(hit.el).toBeUndefined();
    expect(hit.error).toMatch(/ambiguous/);
    expect(hit.error).toContain('"[2]"');
  });

  test('a bare number with no such label is an element number', () => {
    expect(ui.findElement(s, '1').el.n).toBe('New');
    expect(ui.findElement(s, 1).el.n).toBe('New');
  });

  test('labelOnly never reads the value as a number', () => {
    expect(ui.findElement(s, '1', { labelOnly: true }).el).toBeUndefined();
    expect(ui.findElement(s, '2', { labelOnly: true }).el.n).toBe('2');
  });

  test('two identical buttons in different rows must be selected by reference', () => {
    const many = snap([{p:'w/0',k:'button',n:'Buy'}, {p:'w/1',k:'button',n:'Buy'}]);
    new ui.RefTable().assign(many);
    expect(ui.findElement(many,'Buy').error).toMatch(/2 elements match/);
    expect(ui.findElement(many,'['+many.elements[1].num+']').el.p).toBe('w/1');
  });

  test('several different matches list the candidates', () => {
    const many = snap([
      { p: 'w/0', k: 'button', n: 'Open file' },
      { p: 'w/1', k: 'link', n: 'Open folder' },
      { p: 'w/2', k: 'button', n: 'Open recent' },
    ]);
    new ui.RefTable().assign(many);
    const hit = ui.findElement(many, 'open');
    expect(hit.error).toMatch(/3 elements match/);
  });

  test('unknown labels and empty input are errors', () => {
    expect(ui.findElement(s, 'Zebra').error).toMatch(/No element labelled/);
    expect(ui.findElement(s, '').error).toBeTruthy();
    expect(ui.findElement(s, undefined).error).toBeTruthy();
  });
});

describe('elementAt / parseMenuPath', () => {
  test('finds the smallest element containing a point', () => {
    const s = snap([
      { p: 'w/0', k: 'row', n: 'Row', f: [0, 0, 400, 100] },
      { p: 'w/0.0', k: 'button', n: 'Delete', f: [300, 30, 60, 30] },
    ]);
    expect(ui.elementAt(s, 320, 40).n).toBe('Delete');
    expect(ui.elementAt(s, 20, 40).n).toBe('Row');
    expect(ui.elementAt(s, 900, 900)).toBeNull();
  });

  test('splits menu paths on the usual separators', () => {
    expect(ui.parseMenuPath('File > Save As…')).toEqual(['File', 'Save As…']);
    expect(ui.parseMenuPath('Format → Font → Bold')).toEqual(['Format', 'Font', 'Bold']);
    expect(ui.parseMenuPath(['Edit', ' Copy '])).toEqual(['Edit', 'Copy']);
    expect(ui.parseMenuPath('')).toEqual([]);
    expect(ui.parseMenuPath(undefined)).toEqual([]);
  });
});

describe('classifyRisk', () => {
  const policy = { ...ui.DEFAULT_POLICY };

  test('ordinary steps run without asking', () => {
    expect(ui.classifyRisk({ verb: 'press', label: 'New', app: 'Notes' }, policy).level).toBe('allow');
    expect(ui.classifyRisk({ verb: 'menu', label: 'Format', app: 'TextEdit' }, policy).level).toBe('allow');
    expect(ui.classifyRisk({ verb: 'type', kind: 'field', label: 'Title', app: 'Notes' }, policy).level).toBe('allow');
  });

  test.each(['Delete', 'Move to Trash', 'Send', 'Pay now', 'Erase All Content', 'Sign Out', 'Allow', "Don't Save", 'Empty Trash…'])(
    'asks before pressing "%s"', (label) => {
      expect(ui.classifyRisk({ verb: 'press', label, app: 'App' }, policy).level).toBe('confirm');
    });

  test('words that merely contain a risky word do not trigger', () => {
    expect(ui.classifyRisk({ verb: 'press', label: 'Sender name', app: 'App' }, policy).level).toBe('allow');
    expect(ui.classifyRisk({ verb: 'press', label: 'Repost settings', app: 'App' }, policy).level).toBe('allow');
  });

  test('asks before typing into a password field', () => {
    expect(ui.classifyRisk({ verb: 'type', kind: 'secure', label: 'Password', app: 'App' }, policy).level).toBe('confirm');
  });

  test('asks for every step in a password manager', () => {
    expect(ui.classifyRisk({ verb: 'press', label: 'Next', app: '1Password 7' }, policy).level).toBe('confirm');
    expect(ui.classifyRisk({ verb: 'open', app: 'Keychain Access' }, policy).level).toBe('confirm');
  });

  test('blocked apps are refused outright', () => {
    const strict = { ...policy, blockedApps: ['Terminal'] };
    expect(ui.classifyRisk({ verb: 'press', label: 'New', app: 'Terminal' }, strict).level).toBe('block');
  });

  test('confirm:"never" and confirm:"always" override the label check', () => {
    expect(ui.classifyRisk({ verb: 'press', label: 'Delete', app: 'App' }, { ...policy, confirm: 'never' }).level).toBe('allow');
    expect(ui.classifyRisk({ verb: 'press', label: 'New', app: 'App' }, { ...policy, confirm: 'always' }).level).toBe('confirm');
  });

  test('a blocked app stays blocked even with confirm:"never"', () => {
    const p = { ...policy, confirm: 'never', blockedApps: ['Bank'] };
    expect(ui.classifyRisk({ verb: 'press', label: 'OK', app: 'Bank' }, p).level).toBe('block');
  });
});
