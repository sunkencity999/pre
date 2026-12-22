// Where the user's desktop is (src/desktop.js), and what follows from it:
// which tools the model is offered, what the system prompt says, and what a
// desktop tool answers where there is no desktop.
//
// A PRE in a container has no screen. It used to offer `screenshot`,
// `window_list` and `display_info` all the same, answer "Error taking
// screenshot" with no reason, and tell the model it was "running locally on
// Linux" — which left the model probing for a display.

const platform = require('../src/platform');

const saved = {};
const ENV = ['PRE_DESKTOP', 'PRE_IN_CONTAINER', 'PRE_HOST_BRIDGE_TOKEN', 'PRE_HOST_BRIDGE_TOKEN_FILE', 'DISPLAY', 'WAYLAND_DISPLAY'];

beforeEach(() => {
  for (const k of ENV) saved[k] = process.env[k];
  // Nothing in this file may reach a bridge token of the machine it runs on.
  delete process.env.PRE_HOST_BRIDGE_TOKEN;
  process.env.PRE_HOST_BRIDGE_TOKEN_FILE = require('path').join(require('os').tmpdir(), `pre-no-token-${process.pid}`);
});
afterEach(() => {
  for (const k of ENV) { if (saved[k] === undefined) delete process.env[k]; else process.env[k] = saved[k]; }
  require('../src/desktop')._forget();
  require('../src/host-bridge')._reset();
});

function noDesktop({ container = true } = {}) {
  process.env.PRE_DESKTOP = '0';
  process.env.PRE_IN_CONTAINER = container ? '1' : '0';
  const desktop = require('../src/desktop');
  desktop._forget();
  return desktop;
}

describe('platform: is there a screen, is this a container', () => {
  test('PRE_DESKTOP=0 switches the desktop off anywhere, and says so', () => {
    const s = platform.desktopSession({ PRE_DESKTOP: '0' });
    expect(s.ok).toBe(false);
    expect(s.reason).toMatch(/switched off/);
  });

  test('macOS and Windows have a screen; Linux only with DISPLAY or WAYLAND_DISPLAY', () => {
    if (platform.IS_LINUX) {
      expect(platform.desktopSession({}).ok).toBe(false);
      expect(platform.desktopSession({ DISPLAY: ':0' })).toMatchObject({ ok: true });
      expect(platform.desktopSession({ WAYLAND_DISPLAY: 'wayland-0' })).toMatchObject({ ok: true, wayland: true });
    } else {
      expect(platform.desktopSession({}).ok).toBe(true);
    }
  });

  test('on Linux without a screen the reason names the container when there is one', () => {
    if (!platform.IS_LINUX) return;
    process.env.PRE_IN_CONTAINER = '1';
    expect(platform.desktopSession({}).reason).toMatch(/inside a container/);
    process.env.PRE_IN_CONTAINER = '0';
    expect(platform.desktopSession({}).reason).toMatch(/no screen session/);
  });

  test('PRE_IN_CONTAINER overrides the detection either way', () => {
    process.env.PRE_IN_CONTAINER = '1';
    expect(platform.inContainer()).toBe(true);
    process.env.PRE_IN_CONTAINER = '0';
    expect(platform.inContainer()).toBe(false);
  });

  test('captureScreen answers with a path or with a reason, never with nothing', () => {
    expect(typeof platform.captureScreen).toBe('function');
    if (platform.IS_LINUX && !process.env.DISPLAY && !process.env.WAYLAND_DISPLAY) {
      const r = platform.captureScreen();
      expect(r.path).toBeUndefined();
      expect(r.error).toMatch(/screen/);
    }
  });
});

describe('no desktop: a container without the host bridge', () => {
  test('where() is none and the reason is in plain words', () => {
    const desktop = noDesktop();
    expect(desktop.where()).toBe('none');
    expect(desktop.reason()).toMatch(/switched off|no screen/);
    expect(desktop.describe()).toMatchObject({ where: 'none', tools: [], computer: { available: false } });
  });

  test('no desktop tool is offered to the model, and nothing else is lost', () => {
    const { buildToolDefs } = require('../src/tools-defs');
    const before = buildToolDefs().map((t) => t.function.name);
    const desktop = noDesktop();
    const after = buildToolDefs().map((t) => t.function.name);
    for (const name of desktop.TOOLS) expect(after).not.toContain(name);
    expect(after).toEqual(expect.arrayContaining(['bash', 'read_file', 'web_fetch', 'request_tools']));
    expect(before.filter((n) => !desktop.TOOLS.includes(n))).toEqual(after);
  });

  test('loading the desktop tool group lists only what exists here, and says why the rest does not', () => {
    const domain = ['computer', 'window_list', 'window_focus', 'display_info', 'clipboard_read', 'clipboard_write', 'open_app', 'notify'];
    const desktop = noDesktop();
    const none = desktop.usable([...domain, 'process_list']);
    expect(none.names).toEqual(['process_list']);          // tools of other groups are untouched
    expect(none.missing).toEqual(domain);
    expect(none.note).toMatch(/Not available here: computer, window_list/);
    expect(none.note).toContain(desktop.reason());         // the same reason every desktop tool gives
    expect(none.note).toMatch(/do not look for a display/);
  });

  test('with a desktop, loading the group lists its tools and adds no note', () => {
    delete process.env.PRE_DESKTOP;
    process.env.DISPLAY = ':99';                           // a screen session, on Linux
    const desktop = require('../src/desktop');
    desktop._forget();
    const some = desktop.usable(['window_list', 'display_info', 'process_list']);
    expect(some.names).toEqual(['window_list', 'display_info', 'process_list']);
    expect(some.note).toBe('');
  });

  test('a desktop tool called anyway answers with the reason, as a failure', async () => {
    const desktop = noDesktop();
    const outcome = require('../src/tool-outcome');
    for (const name of ['screenshot', 'window_list', 'display_info', 'computer', 'clipboard_read', 'notify']) {
      const out = await desktop.run(name, { action: 'see' });
      expect(outcome.failed(out)).toBe(true);
      expect(out).toMatch(/not possible here/);
      expect(out).toMatch(/do not look for a display/);
    }
  });

  test('the dispatcher sends the desktop tools through it', async () => {
    noDesktop();
    const { executeTool } = require('../src/tools');
    const out = await executeTool('screenshot', {}, process.cwd(), {});
    expect(out).toMatch(/^Error: screenshot is not possible here/);
    expect(await executeTool('window_list', {}, process.cwd(), {})).toMatch(/^Error: window_list is not possible here/);
  });

  test('the system prompt says there is no desktop, and why, and what to do about it', () => {
    const desktop = noDesktop();
    const block = desktop.promptBlock();
    expect(block).toMatch(/NO DESKTOP/);
    expect(block).toMatch(/cannot see or operate the user's screen/);
    expect(block).toMatch(/Do not run commands to look for a display/);
    expect(block).toMatch(/pre-host-bridge/);
    expect(block).toMatch(/--desktop/);
    const { buildSystemPrompt } = require('../src/context');
    const prompt = buildSystemPrompt(process.cwd());
    expect(prompt).toContain(block);
    expect(prompt).not.toMatch(/COMPUTER USE \(Desktop Automation\)/);
    expect(prompt).toMatch(/inside a Linux container on the user's machine/);
    expect(prompt).not.toMatch(/with GPU acceleration/);
  });

  test('a machine with no screen that is not a container is not told about the bridge', () => {
    const desktop = noDesktop({ container: false });
    expect(desktop.promptBlock()).toMatch(/NO DESKTOP/);
    expect(desktop.promptBlock()).not.toMatch(/pre-host-bridge/);
  });

  test('with the bridge set up but no helper attached, the reason says the helper is not running', () => {
    process.env.PRE_HOST_BRIDGE_TOKEN = 'a'.repeat(64);
    const desktop = noDesktop();
    expect(desktop.where()).toBe('none');
    expect(desktop.reason()).toMatch(/helper .* is not running/);
    expect(desktop.status().bridge).toMatchObject({ configured: true, connected: false });
  });

  test('status() is what the page gets: where, why, nothing private', () => {
    const desktop = noDesktop();
    const s = desktop.status();
    expect(s).toMatchObject({ where: 'none', computer: 'none', container: true, bridge: { configured: false, connected: false } });
    expect(s.reason).toBeTruthy();
    expect(JSON.stringify(s)).not.toMatch(/token/i);
  });
});

describe('a desktop on this machine: nothing changes', () => {
  test('on a machine with a screen the prompt has no extra block', () => {
    delete process.env.PRE_DESKTOP;
    const desktop = require('../src/desktop');
    desktop._forget();
    if (desktop.where() !== 'local') return; // a CI runner with no screen
    expect(desktop.promptBlock()).toBe('');
    expect(desktop.describe().tools).toEqual(expect.arrayContaining(['screenshot', 'window_list', 'notify']));
  });

  test('the computer tool\'s words fit the system it will operate', () => {
    const spec = require('../src/tools/computer-spec');
    expect(spec.promptFor({ os: 'macos', elementControl: true })).toMatch(/cmd\+s/);
    expect(spec.promptFor({ os: 'windows', elementControl: true })).toMatch(/ctrl\+s/);
    expect(spec.promptFor({ os: 'windows', elementControl: true })).toMatch(/powershell_script/);
    expect(spec.promptFor({ os: 'linux', elementControl: true })).toMatch(/shell scripts/);
    expect(spec.promptFor({ os: 'macos', elementControl: false })).toMatch(/Spotlight \(Cmd\+Space\)/);
    expect(spec.promptFor({ os: 'windows', elementControl: false })).toMatch(/Start Menu \(Win key\)/);
    expect(spec.definitionFor({ elementControl: true }).properties.element).toBeDefined();
    expect(spec.definitionFor({ elementControl: false }).properties.element).toBeUndefined();
  });
});

describe('the system tools say why', () => {
  const system = require('../src/tools/system');
  const outcome = require('../src/tool-outcome');

  test('notify without a title is a failure the rule recognises', () => {
    expect(outcome.failed(system.notify({}))).toBe(true);
  });

  test('on Linux without a screen every desktop tool names the missing screen', () => {
    if (!platform.IS_LINUX) return;
    delete process.env.DISPLAY;
    delete process.env.WAYLAND_DISPLAY;
    process.env.PRE_IN_CONTAINER = '1';
    for (const out of [
      system.screenshot({}), system.windowList(), system.displayInfo(), system.clipboardRead(),
      system.clipboardWrite({ content: 'x' }), system.notify({ title: 't', message: 'm' }),
      system.windowFocus({ app: 'Files' }), system.openApp({ target: 'Files' }),
    ]) {
      expect(outcome.failed(out)).toBe(true);
      expect(out).toMatch(/inside a container, which has no screen/);
    }
  });

  test('display_info has a Linux answer of its own (it used to run a macOS program there)', () => {
    const src = require('fs').readFileSync(require.resolve('../src/tools/system'), 'utf-8');
    expect(src).toMatch(/if \(platform\.IS_LINUX\) return linuxDisplayInfo\(\)/);
    expect(src).toMatch(/xrandr --query/);
  });
});

describe('a screenshot is carried as the picture, not as a file name on another machine', () => {
  const local = require('../src/tools/desktop-local');
  const fs = require('fs');
  const os = require('os');
  const path = require('path');

  test('a saved screenshot becomes the picture itself, and says where the file is', () => {
    const file = path.join(os.tmpdir(), `pre-shot-${process.pid}.png`);
    fs.writeFileSync(file, Buffer.from([0x89, 0x50, 0x4e, 0x47, 1, 2, 3]));
    try {
      const out = JSON.parse(local._pictureResult(`Screenshot saved: ${file}`));
      expect(out.action).toBe('screenshot');
      expect(Buffer.from(out.screenshot, 'base64').equals(fs.readFileSync(file))).toBe(true);
      expect(out.message).toContain(file);
    } finally {
      fs.unlinkSync(file);
    }
  });

  test('an error, a missing file or an empty one stays as the text it was', () => {
    const err = 'Error: could not take a screenshot: scrot is not installed';
    expect(local._pictureResult(err)).toBe(err);
    const gone = `Screenshot saved: ${path.join(os.tmpdir(), 'pre-no-such-shot.png')}`;
    expect(local._pictureResult(gone)).toBe(gone);
    const empty = path.join(os.tmpdir(), `pre-empty-${process.pid}.png`);
    fs.writeFileSync(empty, '');
    try { expect(local._pictureResult(`Screenshot saved: ${empty}`)).toBe(`Screenshot saved: ${empty}`); } finally { fs.unlinkSync(empty); }
  });
});
