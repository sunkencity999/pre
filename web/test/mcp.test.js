// Tests for the MCP client manager (mcp.js). This module became load-bearing
// once external MCP servers (mechanic/drift) shipped, and had zero coverage.
// We mock the SDK Client + transports and drive the real connect/call/status
// logic — including the new call timeout added for hung subprocesses.

const os = require('os');
const path = require('path');
const fs = require('fs');

// Isolate config writes and make the call-timeout fast + deterministic.
const mockHome = path.join(os.tmpdir(), `pre-mcp-test-${process.pid}`);
fs.mkdirSync(path.join(mockHome, '.pre'), { recursive: true });
process.env.HOME = mockHome;
process.env.PRE_MCP_TIMEOUT_MS = '100';

// The fake Client delegates to a per-test behavior object (jest allows factory
// references to vars prefixed with "mock").
let mockBehavior = {};
jest.mock('@modelcontextprotocol/sdk/client/index.js', () => ({
  Client: class {
    async connect() { return mockBehavior.connect ? mockBehavior.connect() : undefined; }
    async listTools() { return mockBehavior.listTools ? mockBehavior.listTools() : { tools: [] }; }
    async callTool(a) { return mockBehavior.callTool ? mockBehavior.callTool(a) : { content: [] }; }
    async close() { if (mockBehavior.close) return mockBehavior.close(); }
  },
}));
jest.mock('@modelcontextprotocol/sdk/client/stdio.js', () => ({ StdioClientTransport: class {} }));
jest.mock('@modelcontextprotocol/sdk/client/streamableHttp.js', () => ({ StreamableHTTPClientTransport: class {} }));

const mcp = require('../src/mcp');

const CFG = { command: '/bin/true', args: ['server'], env: {} };

afterAll(() => { try { fs.rmSync(mockHome, { recursive: true, force: true }); } catch {} });

beforeEach(async () => {
  mockBehavior = {};
  // Disconnect + deconfigure anything left from a prior test.
  for (const name of Object.keys(mcp.getStatus())) {
    await mcp.disconnectServer(name);
    await mcp.removeServer(name);
  }
});

describe('mcp — connect + discovery', () => {
  test('connectServer populates getStatus and namespaces tools in getAllTools', async () => {
    mockBehavior.listTools = () => ({ tools: [
      { name: 'is_this_normal', description: 'd', inputSchema: { type: 'object', properties: {} } },
      { name: 'doctor', description: 'd', inputSchema: { type: 'object', properties: {} } },
    ] });
    mcp.addServer('mechanic', CFG);       // config-file entry (getStatus reads config)
    await mcp.connectServer('mechanic', CFG);

    const status = mcp.getStatus();
    expect(status.mechanic.connected).toBe(true);
    expect(status.mechanic.tools).toBe(2);

    // getAllTools reflects live connections and namespaces each tool.
    const names = mcp.getAllTools().map(t => (t.function && t.function.name) || t.name);
    expect(names).toContain('mcp__mechanic__is_this_normal');
    expect(names).toContain('mcp__mechanic__doctor');
  });

  test('a connect failure is isolated (throws, connected stays false)', async () => {
    mockBehavior.connect = () => { throw new Error('spawn failed'); };
    mcp.addServer('drift', CFG);
    await expect(mcp.connectServer('drift', CFG)).rejects.toThrow(/spawn failed/);
    expect(mcp.getStatus().drift.connected).toBe(false);
    expect(mcp.getAllTools().some(t => ((t.function && t.function.name) || t.name).startsWith('mcp__drift__'))).toBe(false);
  });
});

describe('mcp — callTool routing + formatting', () => {
  beforeEach(async () => {
    mockBehavior.listTools = () => ({ tools: [{ name: 'doctor', description: 'd', inputSchema: { type: 'object', properties: {} } }] });
    await mcp.connectServer('mechanic', CFG);
  });

  test('routes mcp__server__tool to the right server/tool and joins text content', async () => {
    let seen = null;
    mockBehavior.callTool = (a) => { seen = a; return { content: [{ type: 'text', text: '{"ok":true}' }] }; };
    const out = await mcp.callTool('mcp__mechanic__doctor', { x: 1 });
    expect(seen).toEqual({ name: 'doctor', arguments: { x: 1 } });
    expect(out).toBe('{"ok":true}');
  });

  test('unknown server throws "not connected"', async () => {
    await expect(mcp.callTool('mcp__ghost__doctor', {})).rejects.toThrow(/not connected/);
  });

  test('a hung call rejects via the timeout instead of blocking forever', async () => {
    mockBehavior.callTool = () => new Promise(() => {}); // never resolves
    const t0 = Date.now();
    await expect(mcp.callTool('mcp__mechanic__doctor', {})).rejects.toThrow(/timed out/);
    expect(Date.now() - t0).toBeLessThan(2000); // fired near the 100ms cap, not hung
  });
});
