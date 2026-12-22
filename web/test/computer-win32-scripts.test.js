// The Windows pointer/keyboard/window layer (computer-win32.js) builds
// PowerShell scripts as text. These tests capture every script it would run —
// without running any of them — and check that each is something Windows
// PowerShell can actually execute.
//
// Background: the scripts used to be flattened onto one line and passed through
// cmd.exe. That turned every `Add-Type @' … '@` here-string into a parse error,
// so clicks, drags, scrolling and window focus silently did nothing.
//
// Where `pwsh` is installed, a real PowerShell parser checks each script and the
// embedded C# is compiled. Nothing here touches the pointer, keyboard or screen.

const fs = require('fs');
const os = require('os');
const path = require('path');
const childProcess = require('child_process');

const realExecFileSync = childProcess.execFileSync;
const win32 = require('../src/tools/computer-win32');

/** Run fn with PowerShell stubbed out; return the scripts it tried to run. */
function capture(fn, reply = '') {
  const scripts = [];
  const spy = jest.spyOn(childProcess, 'execFileSync').mockImplementation((file, args) => {
    expect(file).toBe('powershell.exe');
    const at = args.indexOf('-EncodedCommand');
    expect(at).toBeGreaterThan(-1);
    scripts.push(Buffer.from(args[at + 1], 'base64').toString('utf16le'));
    return typeof reply === 'function' ? reply(scripts.length) : reply;
  });
  try { fn(); } finally { spy.mockRestore(); }
  return scripts;
}

const CALLS = {
  isAvailable: () => win32.isAvailable(),
  getScreenSize: () => win32.getScreenSize(),
  screenshotFull: () => win32.takeScreenshot(null, 1600),
  screenshotRegion: () => win32.takeScreenshot({ x: 10, y: 20, width: 300, height: 200 }, 1600),
  screenshotResize: () => win32.takeScreenshot(null, 800),
  click: () => win32.mouseAction('click', 10.4, 20.6),
  doubleClick: () => win32.mouseAction('double_click', 10, 20),
  rightClick: () => win32.mouseAction('right_click', 10, 20),
  move: () => win32.mouseAction('move', 10, 20),
  drag: () => win32.mouseDrag(1, 2, 300, 400),
  scrollDown: () => win32.mouseScroll(50, 60, 'down', 3),
  scrollUp: () => win32.mouseScroll(50, 60, 'up', 2),
  typeText: () => win32.typeText('it\'s 100% (done) + {ok}\nnext\tline'),
  keyCombo: () => win32.pressKey('ctrl+shift+s'),
  keyNamed: () => win32.pressKey('enter'),
  keyChar: () => win32.pressKey("'"),
  getWindowBounds: () => win32.getWindowBounds("note'pad.exe"),
  focusWindow: () => win32.focusWindow('notepad'),
  getForegroundApp: () => win32.getForegroundApp(),
  getCursorPosition: () => win32.getCursorPosition(),
};

function allScripts() {
  const out = {};
  for (const [name, fn] of Object.entries(CALLS)) {
    // "3000,2000" makes the screenshot path take its resize branch too.
    const scripts = capture(fn, name.startsWith('screenshot') ? '3000,2000' : '');
    scripts.forEach((s, i) => { out[scripts.length > 1 ? `${name}#${i + 1}` : name] = s; });
  }
  return out;
}

describe('computer-win32 — the PowerShell it generates', () => {
  const scripts = allScripts();

  test('every action produces a script', () => {
    for (const name of Object.keys(CALLS)) {
      expect(Object.keys(scripts).some((k) => k === name || k.startsWith(`${name}#`))).toBe(true);
    }
    expect(Object.keys(scripts).some((k) => k.startsWith('screenshotResize#'))).toBe(true);
  });

  test('here-strings keep their line breaks', () => {
    let withHereString = 0;
    for (const [name, script] of Object.entries(scripts)) {
      if (!script.includes("@'")) continue;
      withHereString++;
      // The opening mark must end its line and the closing mark must start one.
      expect({ name, ok: /@'\r?\n/.test(script) && /\n'@/.test(script) && !/@'[^\r\n]/.test(script) }).toEqual({ name, ok: true });
    }
    expect(withHereString).toBeGreaterThanOrEqual(8);
  });

  test('no script assigns to a read-only automatic variable', () => {
    for (const [name, script] of Object.entries(scripts)) {
      expect({ name, bad: /\$(pid|home|host|pshome|true|false|null)\s*=[^=]/i.test(script) }).toEqual({ name, bad: false });
    }
  });

  test('scripts go to PowerShell directly, as an encoded command', () => {
    const { file, args } = win32._psCommand("Write-Output 'a \"b\" %PATH% ^ & |'");
    expect(file).toBe('powershell.exe');
    expect(args).toEqual(expect.arrayContaining(['-NoProfile', '-NonInteractive', '-EncodedCommand']));
    const decoded = Buffer.from(args[args.length - 1], 'base64').toString('utf16le');
    expect(decoded).toContain("Write-Output 'a \"b\" %PATH% ^ & |'"); // nothing escaped or mangled
  });

  test('coordinates are rounded and a scroll down is negative', () => {
    expect(scripts.click).toContain('[WinInput]::Click(10, 21)');
    expect(scripts.scrollDown).toContain('[WinScroll]::mouse_event([WinScroll]::WHEEL, 0, 0, -360, 0)');
    expect(scripts.scrollUp).toContain('[WinScroll]::mouse_event([WinScroll]::WHEEL, 0, 0, 240, 0)');
    // …which needs a signed parameter to receive it
    expect(scripts.scrollDown).toMatch(/mouse_event\(uint f, uint dx, uint dy, int d, int e\)/);
  });

  test('typed text: specials are braced, line breaks and tabs survive, quotes are doubled', () => {
    expect(win32._sendKeysChunks('a+b')).toEqual(['a{+}b']);
    expect(win32._sendKeysChunks('x\r\ny\tz')).toEqual(['x{ENTER}y{TAB}z']);
    expect(scripts.typeText).toContain("SendWait('it''s 100{%} {(}done{)} {+} {{}ok{}}{ENTER}next{TAB}line')");
  });

  test('long text is split without cutting a {…} token in half', () => {
    const text = '(+)'.repeat(300); // 900 characters, every one of them special
    const chunks = win32._sendKeysChunks(text, 100);
    expect(chunks.length).toBeGreaterThan(1);
    for (const c of chunks) {
      expect(c.length).toBeLessThanOrEqual(100);
      expect(c).toMatch(/^(\{[^{}]\}|\{\{\}|\{\}\})+$/);
    }
    expect(chunks.join('')).toBe(text.replace(/([+()])/g, '{$1}'));
  });

  test('app names are quoted safely and lose their .exe', () => {
    expect(scripts.getWindowBounds).toContain("Get-Process -Name 'note''pad'");
  });

  test('focus restores only a minimised window and reports whether it worked', () => {
    expect(scripts.focusWindow).toContain('IsIconic');
    expect(scripts.focusWindow).toContain("Write-Output 'focused'");
    expect(capture(() => expect(win32.focusWindow('notepad')).toBe(true), 'focused')).toHaveLength(1);
    expect(capture(() => expect(win32.focusWindow('notepad')).toBe(false), 'not-focused')).toHaveLength(1);
  });

  test('a failed pointer or keyboard call is reported, not swallowed', () => {
    const fail = () => { const e = new Error('Command failed'); e.stderr = 'Add-Type : boom\r\n   at line 1'; throw e; };
    const spy = jest.spyOn(childProcess, 'execFileSync').mockImplementation(fail);
    try {
      expect(() => win32.mouseAction('click', 1, 2)).toThrow(/Pointer click failed: Add-Type : boom/);
      expect(() => win32.typeText('hi')).toThrow(/Typing failed/);
      expect(() => win32.pressKey('enter')).toThrow(/Key press failed/);
      expect(() => win32.mouseScroll(1, 2, 'down', 1)).toThrow(/Scroll failed/);
      // Queries fall back to a safe answer instead
      expect(win32.getWindowBounds('notepad')).toBeNull();
      expect(win32.getForegroundApp()).toBe('');
      expect(win32.getCursorPosition()).toBe('0,0');
      expect(win32.getScreenSize()).toEqual({ width: 1920, height: 1080 });
      expect(win32.isAvailable()).toBe(false);
      expect(win32.lastError()).toMatch(/boom/);
    } finally { spy.mockRestore(); }
  });

  test('results are parsed', () => {
    capture(() => expect(win32.getWindowBounds('notepad')).toEqual({ x: -8, y: 0, width: 800, height: 600 }), '-8,0,800,600');
    capture(() => expect(win32.getScreenSize()).toEqual({ width: 2560, height: 1440 }), '2560,1440');
    capture(() => expect(win32.getCursorPosition()).toBe('12,-3'), '12,-3\r\n');
    capture(() => expect(win32.isAvailable()).toBe(true), '1920');
  });
});

// ── With a real PowerShell: parse every script, compile the embedded C# ──

function findPwsh() {
  for (const exe of ['pwsh', 'powershell.exe']) {
    try {
      realExecFileSync(exe, ['-NoProfile', '-Command', '$PSVersionTable.PSVersion.Major'], { encoding: 'utf-8', timeout: 20000, stdio: ['ignore', 'pipe', 'ignore'] });
      return exe;
    } catch { /* try the next */ }
  }
  return null;
}

const PWSH = findPwsh();
const describeWithPwsh = PWSH ? describe : describe.skip;

describeWithPwsh('computer-win32 — checked by PowerShell itself', () => {
  let results = [];

  beforeAll(() => {
    const file = path.join(os.tmpdir(), `pre-win32-scripts-${process.pid}.json`);
    fs.writeFileSync(file, JSON.stringify(allScripts()));
    try {
      const out = realExecFileSync(PWSH, ['-NoProfile', '-File', path.join(__dirname, 'fixtures', 'check-ps-scripts.ps1'), '-Path', file],
        { encoding: 'utf-8', timeout: 120000 });
      results = out.split(/\r?\n/).filter((l) => l.trim().startsWith('{')).map((l) => JSON.parse(l));
    } finally {
      fs.rmSync(file, { force: true });
    }
  }, 150000);

  test('every script parses', () => {
    expect(results.length).toBeGreaterThanOrEqual(Object.keys(CALLS).length);
    expect(results.filter((r) => !r.parses).map((r) => `${r.name}: ${r.parseError}`)).toEqual([]);
  });

  test('every embedded C# block compiles', () => {
    expect(results.filter((r) => r.compileError).map((r) => `${r.name}: ${r.compileError}`)).toEqual([]);
    expect(results.reduce((n, r) => n + r.compiled, 0)).toBeGreaterThanOrEqual(8);
  });

  test('the old one-line form is rejected by the same check (the check can fail)', () => {
    const file = path.join(os.tmpdir(), `pre-win32-flat-${process.pid}.json`);
    const flat = allScripts().click.replace(/\n/g, '; ');
    fs.writeFileSync(file, JSON.stringify({ flat }));
    try {
      const out = realExecFileSync(PWSH, ['-NoProfile', '-File', path.join(__dirname, 'fixtures', 'check-ps-scripts.ps1'), '-Path', file],
        { encoding: 'utf-8', timeout: 60000 });
      const r = JSON.parse(out.split(/\r?\n/).find((l) => l.trim().startsWith('{')));
      expect(r.parses).toBe(false);
      expect(r.parseError).toMatch(/here-string/i);
    } finally {
      fs.rmSync(file, { force: true });
    }
  }, 90000);
});
