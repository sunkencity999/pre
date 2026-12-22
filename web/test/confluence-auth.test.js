// Confluence 401 debugging: (1) request must preserve a context path in the
// base URL, and (2) verify() must distinguish a rejected token (401 → block the
// save) from a reachable authenticated server (200).

const { EventEmitter } = require('events');

jest.mock('https');
const https = require('https');

const { verify, buildSearchCql } = require('../src/tools/confluence');

let route;
let seenPaths;

beforeAll(() => {
  https.request.mockImplementation((options, cb) => {
    const req = new EventEmitter();
    req.write = () => {};
    req.setTimeout = () => {};
    req.destroy = () => {};
    req.end = () => {
      seenPaths.push(options.path);
      const r = route(options);
      const res = new EventEmitter();
      res.statusCode = r.statusCode;
      process.nextTick(() => { cb(res); res.emit('data', Buffer.from(r.body || '{}')); res.emit('end'); });
    };
    return req;
  });
});

beforeEach(() => { seenPaths = []; });

describe('confluence verify() + URL handling', () => {
  test('preserves a context path in the base URL (e.g. /confluence)', async () => {
    route = () => ({ statusCode: 200, body: '{"results":[]}' });
    await verify('https://wiki.example.com/confluence', 'tok');
    expect(seenPaths[0]).toBe('/confluence/rest/api/space?limit=1');
  });

  test('bare host resolves to /rest/api (no phantom prefix)', async () => {
    route = () => ({ statusCode: 200, body: '{"results":[]}' });
    await verify('https://wiki.example.org', 'tok');
    expect(seenPaths[0]).toBe('/rest/api/space?limit=1');
  });

  test('200 -> ok', async () => {
    route = () => ({ statusCode: 200, body: '{"results":[]}' });
    expect(await verify('https://wiki.example.org', 'good')).toEqual({ ok: true });
  });

  test('401 -> not ok and rejected (blocks the save)', async () => {
    route = () => ({ statusCode: 401, body: '{"message":"Client must be authenticated to access this resource."}' });
    const r = await verify('https://wiki.example.org', 'jira-pat-reused');
    expect(r.ok).toBe(false);
    expect(r.rejected).toBe(true);
    expect(r.message).toMatch(/separate/i);
  });

  test('403 (authenticated but forbidden) is NOT a rejected token', async () => {
    route = () => ({ statusCode: 403, body: '{"message":"Forbidden"}' });
    const r = await verify('https://wiki.example.org', 'valid-but-limited');
    expect(r.ok).toBe(false);
    expect(r.rejected).toBe(false);
  });
});

describe('confluence buildSearchCql (free-text -> CQL, honors space)', () => {
  test('wraps plain words as a text search (was passed raw -> CQL parse error)', () => {
    expect(buildSearchCql('style guide', undefined, undefined))
      .toBe('text ~ "style guide"');
  });
  test('scopes to space when a space key is given', () => {
    expect(buildSearchCql('style guide', undefined, 'DEMO'))
      .toBe('(text ~ "style guide") AND space = "DEMO"');
  });
  test('passes a query that already looks like CQL through (still scopes space)', () => {
    expect(buildSearchCql('title ~ "naming"', undefined, 'DEMO'))
      .toBe('(title ~ "naming") AND space = "DEMO"');
  });
  test('explicit cql is used verbatim', () => {
    expect(buildSearchCql('anything', 'space=DEMO and type=page', 'DEMO'))
      .toBe('space=DEMO and type=page');
  });
  test('escapes quotes in free text', () => {
    expect(buildSearchCql('device "tag"', undefined, undefined))
      .toBe('text ~ "device \\"tag\\""');
  });
  test('space-only search lists pages in that space', () => {
    expect(buildSearchCql(undefined, undefined, 'DEMO'))
      .toBe('(type = page) AND space = "DEMO"');
  });
});
