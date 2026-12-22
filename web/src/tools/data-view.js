// PRE — data_view tool (generative UI)
// Turns structured data (columns + rows, or an array of objects) into a polished,
// self-contained INTERACTIVE table artifact: instant search across all cells,
// click-to-sort columns (numeric-aware), and a live row count. The model supplies
// the data; the harness supplies a reliable UI — so answers that are inherently
// tabular (tickets, search results, comparisons, rosters, schedules) come back as
// something the user can explore, not a wall of prose.

const fs = require('fs');
const path = require('path');
const { ARTIFACTS_DIR } = require('../constants');
if (!require('fs').existsSync(ARTIFACTS_DIR)) require('fs').mkdirSync(ARTIFACTS_DIR, { recursive: true });

// Models often stringify arrays/objects — parse them back.
function _coerce(v) {
  if (typeof v === 'string') {
    const t = v.trim();
    if (t.startsWith('[') || t.startsWith('{')) { try { return JSON.parse(t); } catch { /* leave as string */ } }
  }
  return v;
}

function createDataView(args) {
  const title = args.title || 'Data';
  let columns = _coerce(args.columns);
  let rows = _coerce(args.rows);
  const data = _coerce(args.data);

  // Array-of-objects form → derive columns (union of keys) + rows.
  if ((!Array.isArray(rows) || !rows.length) && Array.isArray(data) && data.length) {
    if (!Array.isArray(columns) || !columns.length) {
      const keys = [];
      for (const o of data) if (o && typeof o === 'object') for (const k of Object.keys(o)) if (!keys.includes(k)) keys.push(k);
      columns = keys;
    }
    rows = data.map(o => columns.map(c => (o && typeof o === 'object' ? o[c] : '')));
  }

  if (!Array.isArray(columns)) columns = [];
  if (!Array.isArray(rows)) rows = [];
  // Normalize each row to an array aligned with columns.
  rows = rows.map(r => Array.isArray(r)
    ? r
    : (columns.length ? columns.map(c => (r && typeof r === 'object' ? r[c] : '')) : Object.values(r || {})));

  if (!columns.length && rows.length) columns = rows[0].map((_, i) => `Column ${i + 1}`);
  if (!columns.length || !rows.length) return 'Error: data_view needs a non-empty `data` (array of objects) or `columns` + `rows`.';

  // Stringify cells; keep everything as display strings for the client.
  const cells = rows.map(r => columns.map((_, i) => {
    const v = r[i];
    return v == null ? '' : (typeof v === 'object' ? JSON.stringify(v) : String(v));
  }));

  const html = _renderHtml(title, columns.map(c => String(c)), cells);
  const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 60) || 'data';
  const filename = `${slug}-${Date.now().toString(36)}.html`;
  fs.writeFileSync(path.join(ARTIFACTS_DIR, filename), html);
  return `Interactive table created (${cells.length} rows × ${columns.length} cols): /artifacts/${filename}\nView at: /artifacts/${filename}`;
}

function _renderHtml(title, columns, cells) {
  // Embed data as JSON, neutralizing </script> so the payload can't break out.
  const payload = JSON.stringify({ title, columns, rows: cells }).replace(/</g, '\\u003c');
  return `<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title.replace(/[<>&]/g, '')}</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; margin: 0; padding: 18px; background: #0f172a; color: #e2e8f0; }
  h1 { font-size: 18px; margin: 0 0 12px; }
  .bar { display: flex; gap: 10px; align-items: center; margin-bottom: 10px; }
  #q { flex: 1; padding: 8px 11px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #e2e8f0; font-size: 14px; }
  #count { font-size: 12px; color: #94a3b8; white-space: nowrap; }
  .wrap { overflow: auto; border: 1px solid #334155; border-radius: 8px; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { text-align: left; padding: 8px 11px; border-bottom: 1px solid #24324a; vertical-align: top; }
  th { position: sticky; top: 0; background: #1e293b; cursor: pointer; user-select: none; white-space: nowrap; font-weight: 600; }
  th:hover { background: #26334d; }
  th .arrow { color: #60a5fa; margin-left: 4px; font-size: 11px; }
  tbody tr:hover { background: #172033; }
  td { color: #cbd5e1; }
  @media (prefers-color-scheme: light) {
    body { background: #fff; color: #0f172a; }
    #q, th { background: #f1f5f9; color: #0f172a; border-color: #cbd5e1; }
    .wrap { border-color: #cbd5e1; } th, td { border-color: #e2e8f0; } td { color: #334155; }
    tbody tr:hover { background: #f8fafc; }
  }
</style></head><body>
<div id="app"></div>
<script>
const D = ${payload};
const state = { sort: -1, dir: 1, q: '' };
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const numish = s => s !== '' && !isNaN(parseFloat(s)) && isFinite(s.replace(/[$,%]/g,''));
function view() {
  let rows = D.rows.map((r, i) => ({ r, i }));
  if (state.q) { const q = state.q.toLowerCase(); rows = rows.filter(o => o.r.some(c => String(c).toLowerCase().includes(q))); }
  if (state.sort >= 0) {
    const c = state.sort;
    rows.sort((a, b) => {
      const x = a.r[c] ?? '', y = b.r[c] ?? '';
      const cmp = (numish(x) && numish(y)) ? parseFloat(x.replace(/[$,%]/g,'')) - parseFloat(y.replace(/[$,%]/g,'')) : String(x).localeCompare(String(y));
      return cmp * state.dir;
    });
  }
  return rows;
}
function render() {
  const rows = view();
  const th = D.columns.map((c, i) => '<th data-c="' + i + '">' + esc(c) + (state.sort === i ? '<span class="arrow">' + (state.dir > 0 ? '\\u25B2' : '\\u25BC') + '</span>' : '') + '</th>').join('');
  const tb = rows.map(o => '<tr>' + o.r.map(c => '<td>' + esc(c) + '</td>').join('') + '</tr>').join('');
  document.getElementById('app').innerHTML =
    '<h1>' + esc(D.title) + '</h1>' +
    '<div class="bar"><input id="q" placeholder="Filter ' + D.rows.length + ' rows\\u2026" value="' + esc(state.q) + '"><span id="count">' + rows.length + ' of ' + D.rows.length + '</span></div>' +
    '<div class="wrap"><table><thead><tr>' + th + '</tr></thead><tbody>' + tb + '</tbody></table></div>';
  const q = document.getElementById('q');
  q.oninput = e => { state.q = e.target.value; render(); q2(); };
  document.querySelectorAll('th').forEach(h => h.onclick = () => {
    const c = +h.dataset.c;
    if (state.sort === c) state.dir *= -1; else { state.sort = c; state.dir = 1; }
    render(); q2();
  });
  function q2() { const el = document.getElementById('q'); el.focus(); el.setSelectionRange(el.value.length, el.value.length); }
}
render();
</script></body></html>`;
}

module.exports = { createDataView };
