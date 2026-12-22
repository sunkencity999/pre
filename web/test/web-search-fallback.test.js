// web_search must degrade gracefully: when a Brave API key is configured but
// Brave fails (bad/expired key, rate limit, HTTP 422, network error), the tool
// falls back to DuckDuckGo instead of dead-ending on the provider error.

const fs = require('fs');
const { EventEmitter } = require('events');

const CONN_FILE = '/tmp/pre-web-search-fallback-conn.json';
fs.writeFileSync(CONN_FILE, JSON.stringify({ brave_search_key: 'test-brave-key' }));

jest.mock('../src/constants', () => ({
  CONNECTIONS_FILE: '/tmp/pre-web-search-fallback-conn.json',
  ARTIFACTS_DIR: '/tmp/pre-web-search-fallback-artifacts',
}));

jest.mock('https');
const https = require('https');

const { webSearch, searchResults } = require('../src/tools/web');
const reader = require('../src/tools/web-reader');

const DDG_HTML = `<html><body>
  <a class="result__a" href="https://example.com/found">DuckDuckGo Found It</a>
  <a class="result__snippet">A snippet from the fallback provider.</a>
</body></html>`;

const BRAVE_JSON = JSON.stringify({
  web: { results: [{ title: 'Brave Result', url: 'https://example.com/brave', description: 'from brave' }] },
});

let route; // (url) => { statusCode, body } | { error: Error }

function fakeRes(statusCode, body) {
  const res = new EventEmitter();
  res.statusCode = statusCode;
  res.headers = {};
  res.resume = () => {};
  process.nextTick(() => { res.emit('data', Buffer.from(body)); res.emit('end'); });
  return res;
}

beforeAll(() => {
  https.get.mockImplementation((url, _opts, cb) => {
    const req = new EventEmitter();
    req.destroy = () => {};
    const r = route(url);
    if (r.error) process.nextTick(() => req.emit('error', r.error));
    else process.nextTick(() => cb(fakeRes(r.statusCode, r.body)));
    return req;
  });
});

const isBrave = (url) => url.includes('api.search.brave.com');
const isDDG = (url) => url.includes('duckduckgo.com');

describe('web_search Brave → DuckDuckGo fallback', () => {
  test('Brave HTTP 422 falls back to DuckDuckGo results', async () => {
    route = (url) => {
      if (isBrave(url)) return { statusCode: 422, body: 'Unprocessable' };
      if (isDDG(url)) return { statusCode: 200, body: DDG_HTML };
      return { statusCode: 404, body: '' };
    };
    const out = await webSearch({ query: 'anything' });
    expect(out).toContain('DuckDuckGo Found It');
    expect(out).not.toMatch(/HTTP 422/);
  });

  test('Brave network error falls back to DuckDuckGo', async () => {
    route = (url) => {
      if (isBrave(url)) return { error: new Error('ECONNRESET') };
      if (isDDG(url)) return { statusCode: 200, body: DDG_HTML };
      return { statusCode: 404, body: '' };
    };
    const out = await webSearch({ query: 'anything' });
    expect(out).toContain('DuckDuckGo Found It');
  });

  test('Brave success is used directly (no DuckDuckGo fallback)', async () => {
    let ddgCalled = false;
    route = (url) => {
      if (isBrave(url)) return { statusCode: 200, body: BRAVE_JSON };
      if (isDDG(url)) { ddgCalled = true; return { statusCode: 200, body: DDG_HTML }; }
      return { statusCode: 404, body: '' };
    };
    const out = await webSearch({ query: 'anything' });
    expect(out).toContain('Brave Result');
    expect(ddgCalled).toBe(false);
  });
});

// DuckDuckGo answers a script that searches too often with HTTP 202 and a
// puzzle. That is not "no results", and it must not be reported as such.
describe('a search engine that asks for a human check', () => {
  const CHALLENGE = '<html><body><form id="challenge-form"><div class="anomaly-modal__title">Unfortunately, bots use DuckDuckGo too.</div></form></body></html>';

  beforeAll(() => { fs.writeFileSync(CONN_FILE, JSON.stringify({})); }); // no Brave key: DuckDuckGo only
  afterAll(() => { fs.writeFileSync(CONN_FILE, JSON.stringify({ brave_search_key: 'test-brave-key' })); });

  test('is an error that says what happened, and is marked as blocked', async () => {
    route = () => ({ statusCode: 202, body: CHALLENGE });
    const found = await searchResults('anything', 5);
    expect(found).toMatchObject({ provider: 'duckduckgo', results: [], blocked: true });
    expect(found.error).toMatch(/prove you are human/);

    const out = await webSearch({ query: 'anything' });
    expect(out).toMatch(/^Error: search failed: DuckDuckGo answered with a "prove you are human" page/);
    expect(out).not.toMatch(/No search results found/);
  });

  test('a search that simply finds nothing is still "no results"', async () => {
    route = () => ({ statusCode: 200, body: '<html><body>No results.</body></html>' });
    expect(await searchResults('anything', 5)).toEqual({ provider: 'duckduckgo', results: [] });
    expect(await webSearch({ query: 'anything' })).toBe('No search results found for: anything');
  });

  test('results are data: title, address, snippet', async () => {
    route = () => ({ statusCode: 200, body: DDG_HTML });
    expect(await searchResults('anything', 5)).toEqual({
      provider: 'duckduckgo',
      results: [{ title: 'DuckDuckGo Found It', url: 'https://example.com/found', snippet: 'A snippet from the fallback provider.' }],
    });
  });
});

// With stealth-siphon installed the search page is loaded in its headless
// browser, which a search engine answers where it refuses a script.
describe('searching through stealth-siphon', () => {
  let fetchRaw;
  beforeAll(() => { fs.writeFileSync(CONN_FILE, JSON.stringify({})); });
  afterAll(() => { fs.writeFileSync(CONN_FILE, JSON.stringify({ brave_search_key: 'test-brave-key' })); });
  beforeEach(() => {
    https.get.mockClear();
    jest.spyOn(reader, 'engine').mockReturnValue({});
    fetchRaw = jest.spyOn(reader, 'fetchRaw');
  });
  afterEach(() => { jest.restoreAllMocks(); });

  test('the browser is used when there is one, and PRE\'s own request is not', async () => {
    jest.spyOn(reader, 'canRender').mockReturnValue(true);
    fetchRaw.mockResolvedValue({ status: 200, body: DDG_HTML, mode: 'browser', warnings: [] });
    const out = await webSearch({ query: 'grid storage' });
    expect(out).toContain('DuckDuckGo Found It');
    expect(fetchRaw).toHaveBeenCalledTimes(1);
    expect(fetchRaw).toHaveBeenCalledWith('https://html.duckduckgo.com/html/?q=grid%20storage', { render: 'always', skipRobots: true });
    expect(https.get).not.toHaveBeenCalled();
  });

  test('a browser that fails to start falls back to the library\'s plain request', async () => {
    jest.spyOn(reader, 'canRender').mockReturnValue(true);
    jest.spyOn(console, 'warn').mockImplementation(() => {});
    fetchRaw.mockRejectedValueOnce(new Error('Failed to launch the browser process')).mockResolvedValueOnce({ status: 200, body: DDG_HTML, mode: 'http', warnings: [] });
    const out = await webSearch({ query: 'grid storage' });
    expect(out).toContain('DuckDuckGo Found It');
    expect(fetchRaw.mock.calls.map(c => c[1].render)).toEqual(['always', 'never']);
  });

  test('no browser on this machine: the library\'s plain request', async () => {
    jest.spyOn(reader, 'canRender').mockReturnValue(false);
    fetchRaw.mockResolvedValue({ status: 200, body: DDG_HTML, mode: 'http', warnings: [] });
    await webSearch({ query: 'grid storage' });
    expect(fetchRaw.mock.calls.map(c => c[1].render)).toEqual(['never']);
  });

  test('a human check in the browser too is reported, not hidden', async () => {
    jest.spyOn(reader, 'canRender').mockReturnValue(true);
    fetchRaw.mockResolvedValue({ status: 202, body: '<div class="anomaly-modal__title">bots use DuckDuckGo too</div>', mode: 'browser', warnings: [] });
    const found = await searchResults('grid storage', 5);
    expect(found.blocked).toBe(true);
    expect(found.results).toEqual([]);
  });

  test('a failure of the library is an error, not a crash', async () => {
    jest.spyOn(reader, 'canRender').mockReturnValue(false);
    fetchRaw.mockRejectedValue(new Error('getaddrinfo ENOTFOUND html.duckduckgo.com'));
    expect(await webSearch({ query: 'grid storage' })).toBe('Error: search failed: getaddrinfo ENOTFOUND html.duckduckgo.com');
  });
});
