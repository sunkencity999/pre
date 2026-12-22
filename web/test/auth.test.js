// Tests for bearer-token auth (auth.js)

const fs = require('fs');

jest.mock('../src/constants');
const { AUTH_TOKEN_FILE } = require('../src/constants');

let auth;

beforeEach(() => {
  jest.resetModules();
  delete process.env.PRE_REQUIRE_AUTH;
  try { fs.unlinkSync(AUTH_TOKEN_FILE); } catch {}
  auth = require('../src/auth');
  auth._resetCacheForTests();
});

describe('auth — token generation + persistence', () => {
  test('generates a 64-char hex token and persists it 0600', () => {
    const t = auth.getOrCreateToken();
    expect(t).toMatch(/^[0-9a-f]{64}$/);
    expect(fs.existsSync(AUTH_TOKEN_FILE)).toBe(true);
    expect(fs.readFileSync(AUTH_TOKEN_FILE, 'utf-8').trim()).toBe(t);
    // Unix file modes only — Windows has no POSIX permission bits (reports 0o666).
    if (process.platform !== 'win32') {
      const mode = fs.statSync(AUTH_TOKEN_FILE).mode & 0o777;
      expect(mode).toBe(0o600);
    }
  });

  test('reuses the existing token across calls', () => {
    const a = auth.getOrCreateToken();
    auth._resetCacheForTests();
    const b = auth.getOrCreateToken();
    expect(a).toBe(b);
  });
});

describe('auth — token extraction from requests', () => {
  test('reads Bearer header, X-PRE-Token header, and ?token= query', () => {
    expect(auth.extractTokenFromReq({ headers: { authorization: 'Bearer abc' }, url: '/api/x' })).toBe('abc');
    expect(auth.extractTokenFromReq({ headers: { 'x-pre-token': 'def' }, url: '/api/x' })).toBe('def');
    expect(auth.extractTokenFromReq({ headers: {}, url: '/api/x?token=ghi' })).toBe('ghi');
    expect(auth.extractTokenFromReq({ headers: {}, url: '/api/x' })).toBeNull();
  });

  test('tokenMatches is exact and constant-length-safe', () => {
    const t = auth.getOrCreateToken();
    expect(auth.tokenMatches(t)).toBe(true);
    expect(auth.tokenMatches(t + 'x')).toBe(false);
    expect(auth.tokenMatches('')).toBe(false);
    expect(auth.tokenMatches(null)).toBe(false);
  });
});

describe('auth — REST middleware', () => {
  function mockRes() {
    return {
      statusCode: null,
      body: null,
      status(c) { this.statusCode = c; return this; },
      json(b) { this.body = b; return this; },
    };
  }

  test('passes everything through when auth is disabled', () => {
    const next = jest.fn();
    const res = mockRes();
    auth.restAuthMiddleware({ originalUrl: '/api/sessions', headers: {} }, res, next);
    expect(next).toHaveBeenCalled();
    expect(res.statusCode).toBeNull();
  });

  describe('when PRE_REQUIRE_AUTH=1', () => {
    beforeEach(() => { process.env.PRE_REQUIRE_AUTH = '1'; });

    test('401s a protected path with no token', () => {
      const next = jest.fn();
      const res = mockRes();
      auth.restAuthMiddleware({ originalUrl: '/api/sessions', headers: {} }, res, next);
      expect(next).not.toHaveBeenCalled();
      expect(res.statusCode).toBe(401);
    });

    test('allows health/readiness paths without a token', () => {
      for (const p of ['/api/status', '/api/version', '/v1/models']) {
        const next = jest.fn();
        auth.restAuthMiddleware({ originalUrl: p, headers: {} }, mockRes(), next);
        expect(next).toHaveBeenCalled();
      }
    });

    test('allows a protected path with a valid token', () => {
      const t = auth.getOrCreateToken();
      const next = jest.fn();
      const res = mockRes();
      auth.restAuthMiddleware({ originalUrl: '/api/sessions', headers: { authorization: `Bearer ${t}` } }, res, next);
      expect(next).toHaveBeenCalled();
      expect(res.statusCode).toBeNull();
    });
  });
});

describe('auth — WebSocket authorization', () => {
  test('allows any client when auth is disabled', () => {
    expect(auth.isWsAuthOk({ origin: 'http://localhost:7749', req: { headers: {}, url: '/' } })).toBe(true);
  });

  describe('when PRE_REQUIRE_AUTH=1', () => {
    beforeEach(() => { process.env.PRE_REQUIRE_AUTH = '1'; });

    test('a no-origin local client (buddy/CLI) is allowed without a token', () => {
      expect(auth.isWsAuthOk({ origin: undefined, req: { headers: {}, url: '/' } })).toBe(true);
    });

    test('a browser client (Origin present) needs a valid token', () => {
      const t = auth.getOrCreateToken();
      expect(auth.isWsAuthOk({ origin: 'http://localhost:7749', req: { headers: {}, url: '/' } })).toBe(false);
      expect(auth.isWsAuthOk({ origin: 'http://localhost:7749', req: { headers: {}, url: `/?token=${t}` } })).toBe(true);
      expect(auth.isWsAuthOk({ origin: 'http://localhost:7749', req: { headers: {}, url: '/?token=wrong' } })).toBe(false);
    });
  });
});
