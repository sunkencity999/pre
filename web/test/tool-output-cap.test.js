// capToolOutput bounds a single oversized tool result before it enters model
// context / session history — so one runaway output (huge scrape, giant listing)
// can't balloon the prompt past the context window on its own.

const { capToolOutput } = require('../src/tools');

describe('capToolOutput', () => {
  test('leaves a normal-sized result untouched', () => {
    const s = 'a reasonable tool result';
    expect(capToolOutput(s)).toBe(s);
  });

  test('truncates an oversized result to the cap (+marker) and keeps head & tail', () => {
    const big = 'H'.repeat(20000) + 'M'.repeat(20000) + 'T'.repeat(20000); // 60k chars
    const out = capToolOutput(big, 32000);
    expect(out.length).toBeLessThan(big.length);
    expect(out.length).toBeLessThanOrEqual(32000 + 300); // cap + marker
    expect(out).toMatch(/truncated to protect the context window/);
    expect(out.startsWith('H')).toBe(true); // head preserved
    expect(out.endsWith('T')).toBe(true);   // tail preserved
  });

  test('reports how many characters were omitted', () => {
    const out = capToolOutput('x'.repeat(40000), 32000);
    expect(out).toMatch(/8,000 characters truncated/);
  });

  test('handles non-string input safely', () => {
    expect(capToolOutput(null)).toBe('');
    expect(capToolOutput(undefined)).toBe('');
    expect(capToolOutput(12345)).toBe('12345');
  });
});
