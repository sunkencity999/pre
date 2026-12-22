// Tests for the provider "Test Connection" non-JSON diagnosis (connections.js).
// An OpenAI-compatible endpoint that returns HTML (wrong path, or an auth/error
// page) used to surface only a raw "Unexpected token '<'" parse error.

jest.mock('../src/constants');
const { _diagnoseTestResponse } = require('../src/connections');

describe('_diagnoseTestResponse', () => {
  test('HTML body → actionable message with status and /v1 hint', () => {
    const msg = _diagnoseTestResponse('<html> <head><title>404</title></head></html>', 404);
    expect(msg).toMatch(/HTML, not JSON/);
    expect(msg).toMatch(/HTTP 404/);
    expect(msg).toMatch(/\/v1/);
    expect(msg).not.toMatch(/Unexpected token/); // no raw parser error
  });

  test('leading whitespace before HTML still detected', () => {
    expect(_diagnoseTestResponse('\n\n  <!DOCTYPE html><html></html>', 200)).toMatch(/HTML, not JSON/);
  });

  test('empty body → reachability hint', () => {
    expect(_diagnoseTestResponse('', 502)).toMatch(/Empty response.*HTTP 502/);
  });

  test('non-HTML non-JSON → generic non-JSON message with snippet', () => {
    const msg = _diagnoseTestResponse('upstream connect error or disconnect/reset', 503);
    expect(msg).toMatch(/non-JSON response \(HTTP 503\)/);
    expect(msg).toMatch(/upstream connect error/);
  });

  test('missing status code degrades gracefully', () => {
    expect(_diagnoseTestResponse('<html></html>', undefined)).toMatch(/no status/);
  });

  test('snippet is truncated, not the whole page', () => {
    const huge = '<html>' + 'x'.repeat(5000) + '</html>';
    const msg = _diagnoseTestResponse(huge, 200);
    expect(msg).not.toContain('x'.repeat(200)); // the 5000-char body is not echoed
    expect(msg.length).toBeLessThan(450);        // guidance prose + capped snippet only
  });
});
