// The browser tool's pictures: real base64, whatever shape Puppeteer returns.

const PNG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4, 5, 6, 7, 8, 9];

const mockPage = {
  isClosed: () => false,
  setUserAgent: jest.fn().mockResolvedValue(),
  goto: jest.fn().mockResolvedValue(),
  title: jest.fn().mockResolvedValue('A page'),
  url: () => 'https://example.org/',
  evaluate: jest.fn().mockResolvedValue('page text'),
  waitForNavigation: jest.fn().mockResolvedValue(),
  screenshot: jest.fn(),
};
jest.mock('puppeteer-core', () => ({
  launch: jest.fn().mockResolvedValue({
    connected: true,
    on: jest.fn(),
    pages: jest.fn().mockResolvedValue([mockPage]),
  }),
}));
jest.mock('../src/platform', () => ({ getChromePaths: () => [process.execPath] }));

const browser = require('../src/tools/browser');
const expected = Buffer.from(PNG).toString('base64');

describe('browser tool — screenshots', () => {
  beforeEach(() => {
    mockPage.title.mockReset().mockResolvedValue('A page');
    mockPage.evaluate.mockReset().mockResolvedValue('page text');
    mockPage.waitForNavigation.mockClear();
  });

  test('a Uint8Array, as Puppeteer 22 and later return, becomes base64 and not a list of numbers', async () => {
    mockPage.screenshot.mockResolvedValue(Uint8Array.from(PNG));
    const out = JSON.parse(await browser.browserAction({ action: 'screenshot' }));
    expect(out.screenshot).toBe(expected);
    expect(out.screenshot.startsWith('iVBORw0KGgo')).toBe(true);
    expect(out.screenshot).not.toMatch(/,/);
  });

  test('a Buffer, a string, and a view into a larger buffer all come out the same', async () => {
    const big = new Uint8Array(64);
    big.set(PNG, 20);
    for (const shot of [Buffer.from(PNG), expected, big.subarray(20, 20 + PNG.length)]) {
      mockPage.screenshot.mockResolvedValue(shot);
      const out = JSON.parse(await browser.browserAction({ action: 'screenshot' }));
      expect(out.screenshot).toBe(expected);
    }
  });

  test('navigate returns a readable picture too', async () => {
    mockPage.screenshot.mockResolvedValue(Uint8Array.from(PNG));
    const out = JSON.parse(await browser.browserAction({ action: 'navigate', url: 'https://example.org/' }));
    expect(out.screenshot).toBe(expected);
    expect(out.title).toBe('A page');
    expect(out.text).toBe('page text');
  });

  test('a page that redirects after loading is read once it has settled', async () => {
    mockPage.screenshot.mockResolvedValue(Uint8Array.from(PNG));
    mockPage.title
      .mockRejectedValueOnce(new Error('Execution context was destroyed, most likely because of a navigation.'))
      .mockResolvedValue('After the redirect');
    const out = JSON.parse(await browser.browserAction({ action: 'navigate', url: 'https://example.org/' }));
    expect(out.title).toBe('After the redirect');
    expect(mockPage.waitForNavigation).toHaveBeenCalledTimes(1);
    expect(out.screenshot).toBe(expected);
  });

  test('any other failure is still reported', async () => {
    mockPage.title.mockRejectedValue(new Error('Target closed'));
    await expect(browser.browserAction({ action: 'navigate', url: 'https://example.org/' })).rejects.toThrow('Target closed');
    expect(mockPage.waitForNavigation).not.toHaveBeenCalled();
  });
});
