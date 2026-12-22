// Tests for the OpenAI-compatible "/v1" auto-detect in testProvider.
// A common gotcha: the API lives under /v1 but the user enters the host root.
// The test should retry with /v1 and hand back the corrected Base URL.

const http = require('http');

jest.mock('../src/constants');
const { testProvider } = require('../src/connections');

// A fake OpenAI-compatible server whose behavior per-path is configurable.
function startServer(handler) {
  const srv = http.createServer((req, res) => handler(req, res));
  return new Promise((resolve) => srv.listen(0, '127.0.0.1', () => resolve(srv)));
}
const okBody = JSON.stringify({ model: 'test-model', choices: [{ message: { content: 'hi' } }] });

let server;
afterEach(() => new Promise((r) => (server ? server.close(r) : r())));

test('auto-retries with /v1 when the root path 404s, returns corrected base_url', async () => {
  server = await startServer((req, res) => {
    if (req.url === '/v1/chat/completions') { res.writeHead(200, { 'Content-Type': 'application/json' }); return res.end(okBody); }
    res.writeHead(404, { 'Content-Type': 'text/html' }); res.end('<html><body>404</body></html>');
  });
  const base = `http://127.0.0.1:${server.address().port}`;
  const r = await testProvider({ type: 'openai', base_url: base, api_key: '', model: 'test-model' });
  expect(r.success).toBe(true);
  expect(r.base_url).toBe(base + '/v1');
  expect(r.note).toMatch(/\/v1/);
});

test('does not double-append when the base already ends in /v1', async () => {
  server = await startServer((req, res) => {
    if (req.url === '/v1/chat/completions') { res.writeHead(200, { 'Content-Type': 'application/json' }); return res.end(okBody); }
    res.writeHead(404); res.end('nope');
  });
  const base = `http://127.0.0.1:${server.address().port}/v1`;
  const r = await testProvider({ type: 'openai', base_url: base, api_key: '', model: 'test-model' });
  expect(r.success).toBe(true);
  expect(r.base_url).toBeUndefined(); // no correction needed
});

test('when /v1 also fails, returns the original actionable error (no false success)', async () => {
  server = await startServer((req, res) => { res.writeHead(404, { 'Content-Type': 'text/html' }); res.end('<html>404</html>'); });
  const base = `http://127.0.0.1:${server.address().port}`;
  const r = await testProvider({ type: 'openai', base_url: base, api_key: '', model: 'test-model' });
  expect(r.success).toBe(false);
  expect(r.message).toMatch(/HTML, not JSON/);
});

test('a valid endpoint succeeds without any retry', async () => {
  server = await startServer((req, res) => {
    if (req.url === '/chat/completions') { res.writeHead(200, { 'Content-Type': 'application/json' }); return res.end(okBody); }
    res.writeHead(404); res.end('x');
  });
  const base = `http://127.0.0.1:${server.address().port}`;
  const r = await testProvider({ type: 'openai', base_url: base, api_key: '', model: 'test-model' });
  expect(r.success).toBe(true);
  expect(r.base_url).toBeUndefined();
});
