// Tests for GET /api/machine-awareness (routes/integrations.js) — the endpoint
// that surfaces Mechanic/Drift doctor health for the Settings card. Mounts the
// real router on express and hits it over HTTP; mcp is mocked so we drive the
// connected/not-connected/error branches deterministically.

const express = require('express');
const http = require('http');

jest.mock('../src/mcp', () => ({
  getStatus: jest.fn(),
  callTool: jest.fn(),
  // Unused by this route but imported by the module:
  getAllTools: jest.fn(() => []),
  loadConfig: jest.fn(() => ({ servers: {} })),
  connectServer: jest.fn(),
  disconnectServer: jest.fn(),
  addServer: jest.fn(),
  removeServer: jest.fn(),
}));

const mcp = require('../src/mcp');
const createIntegrationRoutes = require('../src/routes/integrations');

function startServer() {
  const app = express();
  app.use(express.json());
  app.use('/api', createIntegrationRoutes(() => {}));
  return new Promise((resolve) => {
    const srv = app.listen(0, '127.0.0.1', () => resolve(srv));
  });
}

function get(port, path) {
  return new Promise((resolve, reject) => {
    http.get({ host: '127.0.0.1', port, path }, (res) => {
      let body = '';
      res.on('data', (c) => (body += c));
      res.on('end', () => resolve({ status: res.statusCode, json: JSON.parse(body) }));
    }).on('error', reject);
  });
}

let server, port;
beforeAll(async () => { server = await startServer(); port = server.address().port; });
afterAll(() => new Promise((r) => server.close(r)));
beforeEach(() => { mcp.getStatus.mockReset(); mcp.callTool.mockReset(); });

describe('GET /api/machine-awareness', () => {
  test('neither connected → { available: false }', async () => {
    mcp.getStatus.mockReturnValue({});
    const { status, json } = await get(port, '/api/machine-awareness');
    expect(status).toBe(200);
    expect(json).toEqual({ available: false });
  });

  test('both connected → merged doctor output per tool', async () => {
    mcp.getStatus.mockReturnValue({
      mechanic: { connected: true, tools: 5 },
      drift: { connected: true, tools: 5 },
    });
    mcp.callTool.mockImplementation((name) =>
      name === 'mcp__mechanic__doctor'
        ? Promise.resolve(JSON.stringify({ ok: true, sensors: [{ name: 'os', available: true }] }))
        : Promise.resolve(JSON.stringify({ ok: true, collectors: [{ name: 'ports', available: true }] })));

    const { json } = await get(port, '/api/machine-awareness');
    expect(json.available).toBe(true);
    expect(json.mechanic.connected).toBe(true);
    expect(json.mechanic.doctor.sensors[0].name).toBe('os');
    expect(json.drift.doctor.collectors[0].name).toBe('ports');
  });

  test('a doctor call that throws → per-tool error field, still available', async () => {
    mcp.getStatus.mockReturnValue({ mechanic: { connected: true, tools: 5 } });
    mcp.callTool.mockRejectedValue(new Error('boom'));
    const { json } = await get(port, '/api/machine-awareness');
    expect(json.available).toBe(true);
    expect(json.mechanic.error).toMatch(/boom/);
    expect(json.mechanic.doctor).toBeUndefined();
  });

  test('a disconnected server is skipped', async () => {
    mcp.getStatus.mockReturnValue({ mechanic: { connected: false, tools: 0 } });
    const { json } = await get(port, '/api/machine-awareness');
    expect(json).toEqual({ available: false });
    expect(mcp.callTool).not.toHaveBeenCalled();
  });
});
