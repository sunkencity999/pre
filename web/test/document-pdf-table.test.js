// PDF reports were rendering markdown tables as raw "| a | b |" pipe text.
// createPdf now detects pipe-tables (a row followed by a |---|---| separator)
// and renders them as real tables.

const os = require('os');
const path = require('path');
const fs = require('fs');

const TMP = path.join(os.tmpdir(), `pre-doc-table-${process.pid}`);
jest.mock('../src/constants', () => {
  const os2 = require('os');
  const p2 = require('path');
  const dir = p2.join(os2.tmpdir(), `pre-doc-table-${process.pid}`);
  return { ARTIFACTS_DIR: dir, CONNECTIONS_FILE: p2.join(dir, 'connections.json') };
});

const { createDocument, _isTableSeparator, _parseTableRow } = require('../src/tools/document');

afterAll(() => { try { fs.rmSync(TMP, { recursive: true, force: true }); } catch {} });

describe('markdown table helpers', () => {
  test('recognizes separator rows and rejects normal rows', () => {
    expect(_isTableSeparator('|---|---|---|')).toBe(true);
    expect(_isTableSeparator('| :--- | :--: | ---: |')).toBe(true);
    expect(_isTableSeparator('| Project Key | Project Name |')).toBe(false);
    expect(_isTableSeparator('just a paragraph')).toBe(false);
    expect(_isTableSeparator('| DEMO | Example Studio | Software |')).toBe(false);
  });

  test('parses cells, trims, and strips bold', () => {
    expect(_parseTableRow('| DEMO | Example Studio [Software] | Software |'))
      .toEqual(['DEMO', 'Example Studio [Software]', 'Software']);
    expect(_parseTableRow('| **Key** | Name |')).toEqual(['Key', 'Name']);
  });
});

describe('createDocument PDF with a table', () => {
  test('renders a table-containing report to a real, non-trivial PDF', async () => {
    const md = [
      '# Jira Usage Report', '', 'Executive summary.', '', '---', '',
      '## Active Projects', '',
      '| Project Key | Project Name | Category | Sample Active Users |',
      '|---|---|---|---|',
      '| DEMO | Example Studio [Software] | Software | Sample User A, Sample User B, Sample User C |',
      '| LIB | Example Library | Software | Multiple developers |',
      '', 'Trailing paragraph.',
    ].join('\n');

    const out = await createDocument({ title: 'Table Report Test', content: md, format: 'pdf' });
    expect(out).toMatch(/\.pdf/);
    const m = out.match(/\/artifacts\/(\S+\.pdf)/);
    expect(m).toBeTruthy();
    const filePath = path.join(TMP, m[1]);
    const buf = fs.readFileSync(filePath);
    expect(buf.subarray(0, 5).toString()).toBe('%PDF-');
    expect(buf.length).toBeGreaterThan(1000);
  });
});
