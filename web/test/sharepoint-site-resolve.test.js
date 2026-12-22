// SharePoint list_items needs BOTH site_id and list_id. Users paste a list URL
// and the model tended to carry only list_id, hitting
// 'Error: "site_id" and "list_id" are required for list_items.'
// Two fixes are covered here:
//   1. A SharePoint URL passed as site_id resolves to a real Graph site id.
//   2. list_lists output echoes site_id + a ready-to-use list_items call.

const fs = require('fs');
const { EventEmitter } = require('events');

jest.mock('../src/constants', () => ({
  CONNECTIONS_FILE: '/tmp/pre-sp-resolve-connections.json',
  ARTIFACTS_DIR: '/tmp/pre-sp-resolve-artifacts',
}));
const { CONNECTIONS_FILE } = require('../src/constants');

jest.mock('https');
const https = require('https');

const { sharepoint } = require('../src/tools/sharepoint');

function seedConfig() {
  const future = Math.floor(Date.now() / 1000) + 3600;
  fs.writeFileSync(CONNECTIONS_FILE, JSON.stringify({
    microsoft_client_id: 'client-x',
    microsoft_client_secret: 'secret-x',
    microsoft_tenant_id: 'common',
    microsoft_refresh_token: 'refresh-x',
    microsoft_access_token: 'access-x',
    microsoft_token_expiry: future,
  }));
}

let route;
let requestedPaths;
let rawPaths;

beforeAll(() => {
  https.request.mockImplementation((options, cb) => {
    const req = new EventEmitter();
    req.write = () => {};
    req.setTimeout = () => {};
    req.destroy = () => {};
    req.end = () => {
      rawPaths.push(options.path); // exactly what goes on the wire (pre-decode)
      requestedPaths.push(decodeURIComponent(options.path));
      const res = new EventEmitter();
      res.statusCode = 200;
      const body = Buffer.from(JSON.stringify(route(decodeURIComponent(options.path))));
      process.nextTick(() => { cb(res); res.emit('data', body); res.emit('end'); });
    };
    return req;
  });
});

beforeEach(() => {
  seedConfig();
  requestedPaths = [];
  rawPaths = [];
});

describe('sharepoint site resolution + list_lists hint', () => {
  test('a SharePoint URL passed as site_id resolves to a site, then list_items works', async () => {
    route = (p) => {
      if (p.includes('/sites/contoso.sharepoint.com:/operations')) {
        return { id: 'contoso.sharepoint.com,SITE-GUID,WEB-GUID', displayName: 'Operations' };
      }
      if (p.includes('/lists/LIST-1/items')) {
        return { value: [{ id: '1', fields: { ApplicationName: 'Lattice', Owner: 'Jeffrey' } }] };
      }
      return { value: [] };
    };

    const out = await sharepoint({
      action: 'list_items',
      site_id: 'https://contoso.sharepoint.com/operations/Lists/Applications/AllItems.aspx',
      list_id: 'LIST-1',
    });

    expect(requestedPaths.some(p => p.includes('/sites/contoso.sharepoint.com:/operations'))).toBe(true);
    expect(requestedPaths.some(p => p.includes('/sites/contoso.sharepoint.com,SITE-GUID,WEB-GUID/lists/LIST-1/items'))).toBe(true);
    expect(out).toContain('Lattice');
    expect(out).not.toMatch(/required for list_items/);
  });

  test('list_lists echoes site_id and a ready-to-use list_items call', async () => {
    route = (p) => {
      if (p.includes('/sites/SITE-abc/lists')) {
        return { value: [{ id: 'LIST-9', displayName: 'Applications', webUrl: 'https://x/Applications' }] };
      }
      return { value: [] };
    };
    const out = await sharepoint({ action: 'list_lists', site_id: 'SITE-abc' });
    expect(out).toContain('List ID: LIST-9');
    expect(out).toContain('site_id="SITE-abc"');
    expect(out).toContain('list_id="LIST-9"');
  });

  test('list_items without site_id gives a recovery-oriented error', async () => {
    route = () => ({ value: [] });
    const out = await sharepoint({ action: 'list_items', list_id: 'LIST-1' });
    expect(out).toMatch(/needs BOTH "site_id" and "list_id"/);
    expect(out).toMatch(/list_lists|URL/);
  });
  test('$filter is single-encoded (regression: %2520 syntax error)', async () => {
    route = (p) => {
      if (p.includes('/lists/LIST-1/items')) return { value: [{ id: '53', fields: { Title: 'Lattice' } }] };
      return { value: [] };
    };
    const out = await sharepoint({
      action: 'list_items',
      site_id: 'SITE-1',
      list_id: 'LIST-1',
      filter: "(Title eq 'Lattice') or (startswith(Title,'Lattice'))",
    });
    const wire = rawPaths.find(p => p.includes('/lists/LIST-1/items'));
    expect(wire).not.toMatch(/%2520/);
    expect(wire).toMatch(/Title%20eq%20/);
    expect(out).toContain('Lattice');
  });

  test('a filtered list_items with 0 rows nudges toward get_columns', async () => {
    route = () => ({ value: [] });
    const out = await sharepoint({
      action: 'list_items', site_id: 'SITE-1', list_id: 'LIST-1',
      filter: "ApplicationName eq 'Lattice'",
    });
    expect(out).toMatch(/get_columns/);
    expect(out).toMatch(/internal column name|INTERNAL/i);
  });

  test('an unfiltered list_items teaches that field keys are filterable', async () => {
    route = (p) => {
      if (p.includes('/lists/LIST-1/items')) return { value: [{ id: '1', fields: { Title: 'Google Drive' } }] };
      return { value: [] };
    };
    const out = await sharepoint({ action: 'list_items', site_id: 'SITE-1', list_id: 'LIST-1' });
    expect(out).toContain('Title: Google Drive');
    expect(out).toMatch(/reuse the exact field keys/i);
  });

  test('list_items pages past the first page to reach later rows (e.g. item 53)', async () => {
    route = (p) => {
      if (p.includes('$skiptoken=PAGE2')) {
        return { value: [{ id: '53', fields: { Title: 'Lattice', Owner: 'Gavin' } }] };
      }
      if (p.includes('/lists/LIST-1/items')) {
        return {
          value: [{ id: '1', fields: { Title: 'Google Drive' } }, { id: '2', fields: { Title: 'Slack' } }],
          '@odata.nextLink': 'https://graph.microsoft.com/v1.0/sites/SITE-1/lists/LIST-1/items?$skiptoken=PAGE2',
        };
      }
      return { value: [] };
    };
    const out = await sharepoint({ action: 'list_items', site_id: 'SITE-1', list_id: 'LIST-1', count: 100 });
    expect(rawPaths.some(p => p.includes('$skiptoken=PAGE2'))).toBe(true);
    expect(out).toContain('Lattice');
    expect(out).toContain('Gavin');
  });
});
