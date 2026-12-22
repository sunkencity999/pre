// The page's scripts are plain files with no build step, so nothing checks that
// one calls only what another offers. The research progress card called
// Chat.scrollToBottom(), which chat.js did not expose: every status update threw.

const fs = require('fs');
const path = require('path');

const JS_DIR = path.join(__dirname, '..', 'public', 'js');

function scripts(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap(e => {
    const full = path.join(dir, e.name);
    if (e.isDirectory()) return scripts(full);
    return e.name.endsWith('.js') ? [full] : [];
  });
}

/** The names in the object chat.js returns as `Chat`. */
function chatApi() {
  const src = fs.readFileSync(path.join(JS_DIR, 'chat.js'), 'utf-8');
  const start = src.lastIndexOf('\n  return {');
  expect(start).toBeGreaterThan(-1);
  const block = src.slice(start, src.indexOf('\n  };', start));
  const names = new Set();
  for (const line of block.split('\n').slice(2)) {
    const m = line.match(/^\s*(?:get\s+)?([A-Za-z_$][\w$]*)\s*(?:[,:(]|$)/);
    if (m) names.add(m[1]);
  }
  return names;
}

describe('what the page calls on Chat', () => {
  test('chat.js offers every Chat member the other scripts use', () => {
    const api = chatApi();
    expect(api.has('addMessage')).toBe(true);   // the list was read
    expect(api.has('isStreaming')).toBe(true);  // getters too

    const missing = [];
    for (const file of scripts(JS_DIR)) {
      if (path.basename(file) === 'chat.js') continue;
      const src = fs.readFileSync(file, 'utf-8');
      for (const m of src.matchAll(/(?<![\w$.])Chat\.([A-Za-z_$][\w$]*)/g)) {
        if (!api.has(m[1])) missing.push(`${path.relative(JS_DIR, file)}: Chat.${m[1]}`);
      }
    }
    expect([...new Set(missing)]).toEqual([]);
  });

  test('the research progress card can keep itself in view', () => {
    expect(chatApi().has('scrollToBottom')).toBe(true);
  });
});

/** The names in the object settings.js publishes as `Settings`. */
function settingsApi() {
  const src = fs.readFileSync(path.join(JS_DIR, 'panels', 'settings.js'), 'utf-8');
  const start = src.indexOf('\n  window.Settings = {');
  expect(start).toBeGreaterThan(-1);
  const block = src.slice(start, src.indexOf('\n  };', start));
  const names = new Set();
  for (const line of block.split('\n')) {
    const m = line.match(/^    (?:async\s+)?([A-Za-z_$][\w$]*)\s*[(:,]/);
    if (m) names.add(m[1]);
  }
  return names;
}

// The settings panel is written as HTML strings whose buttons call Settings.x():
// a name that is not there fails only when somebody clicks it.
describe('what the page calls on Settings', () => {
  test('settings.js offers every Settings member the page uses', () => {
    const api = settingsApi();
    expect(api.has('refresh')).toBe(true);      // the list was read

    const missing = [];
    const files = [...scripts(JS_DIR), path.join(JS_DIR, '..', 'index.html')];
    for (const file of files) {
      const src = fs.readFileSync(file, 'utf-8');
      for (const m of src.matchAll(/(?<![\w$.])Settings\.([A-Za-z_$][\w$]*)/g)) {
        if (!api.has(m[1])) missing.push(`${path.relative(JS_DIR, file)}: Settings.${m[1]}`);
      }
    }
    expect([...new Set(missing)]).toEqual([]);
  });

  // The holon deck's page links to PRE's with ?open=connections: its own page has
  // no connections, and a person who lives in the deck needs a way to them.
  test('the address can open the settings, at the connections', () => {
    expect(settingsApi().has('open')).toBe(true);
    const app = fs.readFileSync(path.join(JS_DIR, 'app.js'), 'utf-8');
    expect(app).toMatch(/urlParams\.get\('open'\)/);
    expect(app).toMatch(/Settings\.open\(urlOpen\)/);
    const settings = fs.readFileSync(path.join(JS_DIR, 'panels', 'settings.js'), 'utf-8');
    // the part Settings.open('connections') brings into view is the one the panel draws
    expect(settings).toContain("getElementById('settings-connections')");
    expect(settings).toContain('id="settings-connections"');
  });
});
