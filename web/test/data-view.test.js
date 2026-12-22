// data_view (generative UI): turns structured data into an interactive,
// searchable/sortable table artifact instead of a prose list.

const os = require('os');
const path = require('path');
const fs = require('fs');

const TMP = path.join(os.tmpdir(), `pre-dataview-${process.pid}`);
jest.mock('../src/constants', () => {
  const os2 = require('os');
  const p2 = require('path');
  return { ARTIFACTS_DIR: p2.join(os2.tmpdir(), `pre-dataview-${process.pid}`) };
});

const { createDataView } = require('../src/tools/data-view');

afterAll(() => { try { fs.rmSync(TMP, { recursive: true, force: true }); } catch {} });

function run(args) {
  const out = createDataView(args);
  const m = out.match(/\/artifacts\/(\S+\.html)/);
  let html = null;
  if (m) { html = fs.readFileSync(path.join(TMP, m[1]), 'utf-8'); }
  return { out, html };
}

describe('data_view', () => {
  test('array-of-objects → interactive table with derived columns', () => {
    const { out, html } = run({ title: 'Open Tickets', data: [
      { Key: 'DEMO-1', Summary: 'SharePoint', Priority: 'Low' },
      { Key: 'DEMO-2', Summary: 'Infra', Priority: 'P2' },
    ] });
    expect(out).toMatch(/Interactive table created \(2 rows × 3 cols\)/);
    expect(html.startsWith('<!doctype html>')).toBe(true);
    expect(html).toMatch(/DEMO-1/);
    expect(html).toMatch(/Priority/);
    expect(html).toMatch(/const D =/);
    expect(html).toMatch(/querySelectorAll\('th'\)/);
  });

  test('accepts stringified JSON for rows (models often stringify)', () => {
    const { out, html } = run({ title: 'T', columns: ['A', 'B'], rows: '[[1,"x"],[2,"y"]]' });
    expect(out).toMatch(/2 rows × 2 cols/);
    expect(html).toMatch(/"A"/);
    expect(html).toMatch(/"x"/);
  });

  test('neutralizes an embedded </script> so the payload cannot break out', () => {
    const { html } = run({ title: 'XSS', data: [{ evil: '</script><script>alert(1)</script>' }] });
    expect((html.match(/<\/script>/g) || []).length).toBe(1);
    expect(html).toMatch(/\\u003c\/script>/);
  });

  test('empty input returns an actionable error (no artifact)', () => {
    expect(run({ title: 'Nothing' }).out).toMatch(/needs a non-empty/);
  });
});
