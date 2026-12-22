// Tests for src/tools-defs.js — Ollama tool definition builder
const fs = require('fs');

jest.mock('../src/constants');
jest.mock('../src/ollama', () => ({
  streamChat: jest.fn().mockResolvedValue({ response: '[]' }),
}));
jest.mock('../src/mcp', () => ({
  getConnectedTools: jest.fn().mockReturnValue([]),
  getAllTools: jest.fn().mockReturnValue([]),
  loadConfig: jest.fn().mockReturnValue({ servers: {} }),
}));

const { CONNECTIONS_FILE } = require('../src/constants');
const { invalidateConnectionsCache } = require('../src/context');
const toolsDefs = require('../src/tools-defs');

describe('tools-defs', () => {
  beforeEach(() => {
    fs.writeFileSync(CONNECTIONS_FILE, '{}');
    invalidateConnectionsCache(); // Clear cached config so file changes take effect
  });

  describe('buildToolDefs', () => {
    test('returns an array of tool definitions', () => {
      const tools = toolsDefs.buildToolDefs();
      expect(Array.isArray(tools)).toBe(true);
      expect(tools.length).toBeGreaterThan(30);
    });

    test('each tool has correct structure', () => {
      for (const t of toolsDefs.buildToolDefs()) {
        expect(t.type).toBe('function');
        expect(t.function).toHaveProperty('name');
        expect(t.function).toHaveProperty('description');
        expect(t.function.parameters).toHaveProperty('type', 'object');
        expect(t.function.parameters).toHaveProperty('properties');
      }
    });

    test('includes core tools', () => {
      const names = toolsDefs.buildToolDefs().map(t => t.function.name);
      expect(names).toContain('bash');
      expect(names).toContain('read_file');
      expect(names).toContain('file_write');
      expect(names).toContain('file_edit');
      expect(names).toContain('web_fetch');
      expect(names).toContain('memory_save');
    });

    test('web_fetch offers reading on, plus the page options when stealth-siphon can be loaded', () => {
      const reader = require('../src/tools/web-reader');
      const saved = process.env.PRE_SIPHON;
      const params = () => Object.keys(toolsDefs.buildToolDefs().find(t => t.function.name === 'web_fetch').function.parameters.properties);
      try {
        process.env.PRE_SIPHON = '0';
        reader._reset();
        expect(params()).toEqual(['url', 'offset']);

        delete process.env.PRE_SIPHON;
        reader._reset();
        expect(params()).toEqual(reader.available() ? ['url', 'offset', 'full', 'selector', 'render'] : ['url', 'offset']);
      } finally {
        if (saved === undefined) delete process.env.PRE_SIPHON; else process.env.PRE_SIPHON = saved;
        reader._reset();
      }
    });

    test('includes native app tools on macOS/Windows', () => {
      const { IS_MAC, IS_WIN } = require('../src/platform');
      const names = toolsDefs.buildToolDefs().map(t => t.function.name);
      // Spotlight is always registered (cross-platform)
      expect(names).toContain('spotlight');
      // Native app tools only on macOS or Windows (not Linux CI)
      if (IS_MAC || IS_WIN) {
        expect(names).toContain('apple_mail');
        expect(names).toContain('apple_calendar');
        expect(names).toContain('apple_contacts');
        expect(names).toContain('apple_reminders');
        expect(names).toContain('apple_notes');
      }
    });

    test('includes scheduling tools', () => {
      const names = toolsDefs.buildToolDefs().map(t => t.function.name);
      expect(names).toContain('cron');
      expect(names).toContain('trigger');
    });

    test('tool names are unique', () => {
      const names = toolsDefs.buildToolDefs().map(t => t.function.name);
      expect(new Set(names).size).toBe(names.length);
    });

    test('required fields are arrays', () => {
      for (const t of toolsDefs.buildToolDefs()) {
        if (t.function.parameters.required) {
          expect(Array.isArray(t.function.parameters.required)).toBe(true);
        }
      }
    });

    test('conditional tools absent without credentials', () => {
      const names = toolsDefs.buildToolDefs().map(t => t.function.name);
      expect(names).not.toContain('github');
      expect(names).not.toContain('jira');
      expect(names).not.toContain('servicenow');
      expect(names).not.toContain('dynamics365');
    });

    test('conditional tools appear with credentials', () => {
      fs.writeFileSync(CONNECTIONS_FILE, JSON.stringify({
        github_key: 'ghp_test',
        jira_url: 'https://jira.test', jira_token: 'pat',
      }));
      invalidateConnectionsCache(); // Flush cache so new credentials are read
      const names = toolsDefs.buildToolDefs().map(t => t.function.name);
      expect(names).toContain('github');
      expect(names).toContain('jira');
      fs.writeFileSync(CONNECTIONS_FILE, '{}');
    });

    test('servicenow tool appears with basic auth credentials', () => {
      fs.writeFileSync(CONNECTIONS_FILE, JSON.stringify({
        servicenow_url: 'https://dev12345.service-now.com',
        servicenow_auth_type: 'basic',
        servicenow_username: 'svc',
        servicenow_password: 'pw',
      }));
      invalidateConnectionsCache();
      const names = toolsDefs.buildToolDefs().map(t => t.function.name);
      expect(names).toContain('servicenow');
      fs.writeFileSync(CONNECTIONS_FILE, '{}');
      invalidateConnectionsCache();
    });

    test('servicenow tool appears with OAuth + refresh token', () => {
      fs.writeFileSync(CONNECTIONS_FILE, JSON.stringify({
        servicenow_url: 'https://dev12345.service-now.com',
        servicenow_auth_type: 'oauth',
        servicenow_client_id: 'cid',
        servicenow_client_secret: 'cs',
        servicenow_refresh_token: 'ref',
      }));
      invalidateConnectionsCache();
      const names = toolsDefs.buildToolDefs().map(t => t.function.name);
      expect(names).toContain('servicenow');
      fs.writeFileSync(CONNECTIONS_FILE, '{}');
      invalidateConnectionsCache();
    });

    test('servicenow tool absent when OAuth client set but not yet authorized', () => {
      fs.writeFileSync(CONNECTIONS_FILE, JSON.stringify({
        servicenow_url: 'https://dev12345.service-now.com',
        servicenow_auth_type: 'oauth',
        servicenow_client_id: 'cid',
        servicenow_client_secret: 'cs',
      }));
      invalidateConnectionsCache();
      const names = toolsDefs.buildToolDefs().map(t => t.function.name);
      expect(names).not.toContain('servicenow');
      fs.writeFileSync(CONNECTIONS_FILE, '{}');
      invalidateConnectionsCache();
    });
  });
});
