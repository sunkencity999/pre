// Windows UI Automation helper (pre-uia.ps1), run against a stand-in for
// System.Windows.Automation (fixtures/uia-stub.cs) under PowerShell 7.
//
// This checks the helper's own logic — tree walking, labels, patterns, menus,
// dialog handling, error codes — on machines that are not Windows. It needs
// `pwsh`; without it the suite is skipped. It is not a substitute for a run
// on real Windows.

const { execFileSync, spawnSync } = require('child_process');
const path = require('path');

const HARNESS = path.join(__dirname, 'fixtures', 'run-uia-stub.ps1');

function hasPwsh() {
  if (process.platform === 'win32') return false; // the real assemblies are present there
  try {
    execFileSync('pwsh', ['-NoProfile', '-Command', '$PSVersionTable.PSVersion.Major'], { stdio: 'ignore', timeout: 30000 });
    return true;
  } catch {
    return false;
  }
}

function helper(req, env = {}) {
  const b64 = Buffer.from(JSON.stringify(req), 'utf-8').toString('base64');
  const res = spawnSync('pwsh', ['-NoProfile', '-File', HARNESS, b64], {
    encoding: 'utf-8', timeout: 90000, env: { ...process.env, ...env },
  });
  const out = (res.stdout || '').trim();
  try {
    return JSON.parse(out.slice(out.indexOf('{')));
  } catch {
    throw new Error(`helper returned no JSON.\nstdout: ${out.slice(0, 400)}\nstderr: ${(res.stderr || '').slice(-600)}`);
  }
}

const suite = hasPwsh() ? describe : describe.skip;
const NOTEPAD = { app: 'notepad' };

suite('pre-uia.ps1 against the UI Automation stub', () => {
  jest.setTimeout(120000);

  test('probe and apps answer', () => {
    expect(helper({ cmd: 'probe' }).ok).toBe(true);
    const apps = helper({ cmd: 'apps' });
    expect(apps.ok).toBe(true);
    expect(apps.apps.length).toBeGreaterThan(0);
  });

  test('snapshot maps controls to kinds, labels and state', () => {
    const snap = helper({ cmd: 'snapshot', ...NOTEPAD });
    expect(snap.ok).toBe(true);
    expect(snap.window.title).toBe('Untitled - Notepad');
    expect(snap.menus).toEqual(['File', 'Edit']);
    const by = (name) => snap.elements.find((e) => e.n === name);
    expect(by('Save').k).toBe('button');
    expect(by('Word wrap')).toMatchObject({ k: 'checkbox', c: false });
    expect(by('Text editor')).toMatchObject({ k: 'field', v: 'hello' });
    expect(by('alpha')).toMatchObject({ k: 'row', s: true });
    expect(by('Disabled thing').e).toBe(false);
    // Title bar chrome and off-screen items are left out.
    expect(snap.elements.some((e) => /offscreen/i.test(e.n || ''))).toBe(false);
  });

  test('a password field is labelled but its value is never returned', () => {
    const snap = helper({ cmd: 'snapshot', ...NOTEPAD });
    const secret = snap.elements.find((e) => e.k === 'secure');
    expect(secret.n).toBe('Password:');
    expect(secret.v).toBeUndefined();
    const filled = helper({ cmd: 'fill', ...NOTEPAD, path: secret.p, role: secret.r, name: secret.n, text: 's3cret' });
    expect(filled.ok).toBe(true);
    expect(filled.value).toBeUndefined();
  });

  test('non-ASCII text survives the round trip', () => {
    const res = helper({ cmd: 'fill', ...NOTEPAD, path: 'w/2', role: 'Document', name: 'Text editor', text: 'Bonjour — ✓ "quoted" \\ back' });
    expect(res.ok).toBe(true);
    expect(res.value).toBe('Bonjour — ✓ "quoted" \\ back');
  });

  test('fill can append instead of replacing', () => {
    const res = helper({ cmd: 'fill', ...NOTEPAD, path: 'w/2', role: 'Document', name: 'Text editor', text: ' world', clear: false });
    expect(res.value).toBe('hello world');
  });

  test('press uses the right pattern for buttons, rows and checkboxes', () => {
    expect(helper({ cmd: 'act', ...NOTEPAD, path: 'w/3', role: 'Button', name: 'Save', action: 'press' })).toMatchObject({ ok: true, did: 'invoke' });
    expect(helper({ cmd: 'act', ...NOTEPAD, path: 'w/8.1', role: 'ListItem', name: 'beta', action: 'press' })).toMatchObject({ ok: true, did: 'select' });
    expect(helper({ cmd: 'act', ...NOTEPAD, path: 'w/4', role: 'CheckBox', name: 'Word wrap', action: 'toggle', value: true })).toMatchObject({ ok: true, did: 'toggle' });
    expect(helper({ cmd: 'act', ...NOTEPAD, path: 'w/4', role: 'CheckBox', name: 'Word wrap', action: 'toggle', value: false })).toMatchObject({ ok: true, did: 'already' });
  });

  test('disabled and pattern-less controls report distinct codes', () => {
    expect(helper({ cmd: 'act', ...NOTEPAD, path: 'w/9', role: 'Button', name: 'Disabled thing', action: 'press' }).code).toBe('disabled');
    const none = helper({ cmd: 'act', ...NOTEPAD, path: 'w/10', role: 'Button', name: 'No pattern', action: 'press' });
    expect(none.code).toBe('no_action');
    expect(helper({ cmd: 'fill', ...NOTEPAD, path: 'w/3', role: 'Button', name: 'Save', text: 'x' }).code).toBe('no_action');
  });

  test('a moved element is found again by role and name; a vanished one is stale', () => {
    expect(helper({ cmd: 'act', ...NOTEPAD, path: 'w/99.4', role: 'Button', name: 'Save', action: 'info' })).toMatchObject({ ok: true, exact: false });
    expect(helper({ cmd: 'act', ...NOTEPAD, path: 'w/3', role: 'Button', name: 'Nope', action: 'press' }).code).toBe('stale');
  });

  test('menus list, choose, and explain misses', () => {
    expect(helper({ cmd: 'menu', ...NOTEPAD, path: [] }).menus).toEqual(['File', 'Edit']);
    const listing = helper({ cmd: 'menu', ...NOTEPAD, path: ['File'] });
    expect(listing.did).toBe('list');
    expect(listing.items).toContain('Save As…');
    expect(helper({ cmd: 'menu', ...NOTEPAD, path: ['file', 'save as...'] })).toMatchObject({ ok: true, item: 'Save As…' });
    const miss = helper({ cmd: 'menu', ...NOTEPAD, path: ['File', 'Nope'] });
    expect(miss.code).toBe('no_item');
    expect(miss.available.length).toBeGreaterThan(0);
    expect(helper({ cmd: 'menu', ...NOTEPAD, path: ['File', 'Print'] }).code).toBe('disabled');
  });

  test('an open dialog becomes the window that is described', () => {
    const snap = helper({ cmd: 'snapshot', ...NOTEPAD }, { UIA_STUB_DIALOG: '1' });
    expect(snap.window.title).toBe('Save As');
    expect(snap.elements.map((e) => e.n)).toEqual(expect.arrayContaining(['File name:', 'Save', 'Cancel']));
  });

  test('unknown apps and bad requests fail cleanly', () => {
    expect(helper({ cmd: 'snapshot', app: 'nonexistent' }).code).toBe('no_app');
    expect(helper({ cmd: 'frobnicate' }).ok).toBe(false);
  });
});
