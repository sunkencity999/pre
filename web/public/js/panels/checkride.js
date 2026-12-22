// PRE — Checkride panel
//
// How the model in use rates on the owner's own work, measured by replaying
// moments from past sessions (recorded results stand in for the tools, so
// nothing is run). Four places show it:
//   - the strip above the sidebar tiles: the rating at a glance, opens the panel
//   - the panel: ratings per kind of work, the squawk list, other models,
//     which history is read, and the settings
//   - the flag on each reply: "this was wrong" becomes a squawk (a test)
//   - the logbook card on the welcome screen after a run you have not seen
(() => {
  const e = PRE.escapeHtml;
  const TITLE = 'Checkride';

  let data = null;        // GET /api/checkride — everything the panel shows
  let brief = null;       // GET /api/checkride/summary — strip and welcome card
  let openKind = null;    // kind of work whose cases are listed
  const kindCases = {};   // kind → cases, fetched when a row is opened
  let loaded = null;      // models the server has loaded (null = not asked yet)
  let busy = '';          // a request in flight: 'run' | 'build' | 'stop' | ''
  let notice = null;      // { kind: 'error'|'info', text } shown under the header

  const LEVEL_WORD = { rated: 'Rated', marginal: 'Marginal', low: 'Low', unrated: 'Not rated' };
  const VERDICT = {
    right: 'took the right step',
    repeated: 'repeated the mistake',
    different: 'did something else',
    'no-step': 'answered in words',
  };
  const SOURCE_NAME = { pre: 'PRE', 'claude-code': 'Claude Code', codex: 'Codex' };

  // ── Requests ──

  async function api(path, method, body) {
    const opts = method ? { method, headers: { 'Content-Type': 'application/json' } } : undefined;
    if (opts && body !== undefined) opts.body = JSON.stringify(body);
    const res = await fetch('/api/checkride' + path, opts);
    let json = {};
    try { json = await res.json(); } catch { /* an empty answer */ }
    if (!res.ok) throw new Error(json.error || `Request failed (${res.status})`);
    return json;
  }

  function isShowing() {
    const panel = document.getElementById('right-panel');
    const title = document.getElementById('panel-title');
    return !!panel && !panel.classList.contains('hidden') && !!title && title.textContent === TITLE;
  }

  async function load() {
    try {
      data = await api('');
      brief = briefFrom(data);
    } catch (err) {
      notice = { kind: 'error', text: err.message };
    }
    paint();
    paintStrip();
  }

  async function loadBrief() {
    try { brief = await api('/summary'); } catch { /* the strip keeps what it had */ }
    paintStrip();
    paintWelcome();
  }

  /** The strip's facts, taken from a full overview so it need not be asked twice. */
  function briefFrom(d) {
    const sq = d.squawks || [];
    const level = d.ratings.overall === null ? 'unrated'
      : d.ratings.n < d.thresholds.minCases ? 'unrated'
        : d.ratings.overall >= d.thresholds.rated ? 'rated'
          : d.ratings.overall >= d.thresholds.low ? 'marginal' : 'low';
    return {
      model: d.model, status: d.status, overall: d.ratings.overall, n: d.ratings.n, level,
      cases: d.cases.total,
      squawks: { total: sq.length, open: sq.filter(s => s.status === 'open').length, untested: sq.filter(s => s.status === 'untested').length },
      unseen: (d.logbook || []).find(x => !x.seen) || null,
    };
  }

  // ── Small pieces ──

  const plural = (n, one, many) => `${n} ${n === 1 ? one : (many || one + 's')}`;

  function chip(level, text) {
    return `<span class="cr-chip cr-${level}">${e(text || LEVEL_WORD[level] || level)}</span>`;
  }

  /**
   * A change in points on the cases flown both times (null: nothing to compare).
   * A change no larger than run-to-run noise is said, but not coloured.
   */
  function delta(x) {
    if (!x || x.change === null || x.change === undefined) return '';
    const d = x.change;
    const on = x.changeOn ? ` on the ${plural(x.changeOn, 'case')} flown before` : '';
    if (!d) return `<span class="cr-delta" title="No change${on}">no change</span>`;
    const points = `${d > 0 ? '+' : '−'}${Math.abs(d)}`;
    if (!x.changeClear) return `<span class="cr-delta" title="${points}${on}: no more than the model varies from one run to the next">${points}, within noise</span>`;
    return `<span class="cr-delta ${d > 0 ? 'cr-up' : 'cr-down'}" title="${points}${on}">${points}</span>`;
  }

  /** Backticked commands in a description become code. */
  function step(text) {
    return e(text || '').replace(/`([^`]+)`/g, '<code>$1</code>');
  }

  function sparkline(history) {
    const pts = (history || []).filter(h => typeof h.overall === 'number');
    if (pts.length < 2) return '';
    const w = 120; const h = 26;
    const xs = pts.map((_, i) => (i / (pts.length - 1)) * (w - 4) + 2);
    const ys = pts.map(p => h - 3 - (p.overall / 100) * (h - 6));
    const line = xs.map((x, i) => `${x.toFixed(1)},${ys[i].toFixed(1)}`).join(' ');
    return `<svg class="cr-spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img" aria-label="Rating over the last ${pts.length} runs">
      <polyline points="${line}" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="${xs[xs.length - 1].toFixed(1)}" cy="${ys[ys.length - 1].toFixed(1)}" r="2.4" fill="currentColor"/></svg>`;
  }

  function when(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    if (isNaN(d)) return '';
    return d.toLocaleString(undefined, { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
  }

  function toggle(id, on, handler, label) {
    return `<label class="toggle-switch cr-toggle" title="${e(label)}">
      <input type="checkbox" id="${id}" ${on ? 'checked' : ''} onchange="${handler}" aria-label="${e(label)}">
      <span class="slider"></span></label>`;
  }

  // ── The panel ──

  function paint() {
    if (!isShowing()) return;
    const el = document.getElementById('panel-content');
    if (!el) return;
    if (!data) {
      el.innerHTML = notice
        ? `<div class="cr-notice cr-notice-error">${e(notice.text)}</div>`
        : '<div class="spinner" style="margin:20px auto"></div>';
      return;
    }
    const keep = el.scrollTop;
    el.innerHTML = `<div class="cr">${hero()}${noticeHtml()}${ratings()}${squawks()}${models()}${sources()}${settings()}${logbook()}</div>`;
    el.scrollTop = keep;
  }

  function noticeHtml() {
    const st = data.status || {};
    let html = '';
    if (notice) html += `<div class="cr-notice cr-notice-${notice.kind}">${e(notice.text)}</div>`;
    else if (!st.active && st.phase === 'failed' && st.message) html += `<div class="cr-notice cr-notice-error">${e(st.message)}</div>`;
    else if (!st.active && st.phase === 'cancelled') html += '<div class="cr-notice cr-notice-info">The last run was stopped. What had finished was kept.</div>';
    if (data.stale) {
      html += `<div class="cr-notice cr-notice-info">The history settings changed.
        <button class="btn btn-ghost btn-sm" onclick="window.Checkride.build()" ${busy ? 'disabled' : ''}>Read history again</button></div>`;
    }
    return html;
  }

  function hero() {
    const r = data.ratings;
    const st = data.status || {};
    const b = brief || briefFrom(data);
    const where = data.model.local ? 'on this machine' : 'not on this machine';
    const last = (r.history || [])[r.history.length - 1];
    const lastEntry = (data.logbook || []).find(x => x.mode !== 'squawks' && x.model && x.model.key === data.model.key);

    let meta;
    if (r.overall === null) {
      meta = data.cases.total
        ? `${plural(data.cases.total, 'case')} ready from your history. Not flown yet.`
        : 'Not flown yet.';
    } else {
      meta = `${LEVEL_WORD[b.level]} on ${plural(r.n, 'case')} from your history`
        + (last ? ` · last run ${e(PRE.timeAgo(last.at))}` : '');
    }

    let html = `<div class="cr-hero cr-${b.level}">
      <div class="cr-dial" aria-label="Overall rating">
        <span class="cr-dial-num">${r.overall === null ? '–' : r.overall}</span>
        <span class="cr-dial-of">of 100</span>
      </div>
      <div class="cr-hero-info">
        <div class="cr-hero-model" title="${e(data.model.key)}">${e(data.model.label)}</div>
        <div class="cr-hero-where">${where}</div>
        <div class="cr-hero-meta">${meta} ${delta(lastEntry)}</div>
        ${sparkline(r.history)}
      </div>
    </div>`;

    if (st.active) {
      const pct = st.total ? Math.round((st.done / st.total) * 100) : 0;
      html += `<div class="cr-run">
        <div class="cr-progress"><div id="cr-progress-fill" class="cr-progress-fill" style="width:${pct}%"></div></div>
        <div class="cr-run-row">
          <span id="cr-progress-text" class="cr-run-text">${progressText(st)}</span>
          <button class="btn btn-ghost btn-sm" onclick="window.Checkride.stop()" ${busy === 'stop' ? 'disabled' : ''}>Stop</button>
        </div>
      </div>`;
    } else if (st.building) {
      html += '<div class="cr-run"><div class="cr-run-text">Reading your history…</div></div>';
    } else {
      const q = data.config.quick_sample; const f = data.config.full_sample;
      html += `<div class="cr-actions">
        <button class="btn btn-primary btn-sm" onclick="window.Checkride.run('quick')" ${busy ? 'disabled' : ''} title="Replay ${q} recent steps and retest the squawks">Quick check</button>
        <button class="btn btn-ghost btn-sm" onclick="window.Checkride.run('full')" ${busy ? 'disabled' : ''} title="Replay up to ${f} steps across every kind of work">Full checkride</button>
      </div>`;
      if (r.overall === null) {
        html += `<p class="cr-explain">A checkride replays moments from your own past sessions against this model and compares
          the step it takes with the step you accepted. The recorded results stand in for the tools, so nothing is run and nothing is changed.</p>`;
      }
    }
    return html;
  }

  function progressText(st) {
    const what = st.mode === 'squawks' ? 'Retesting squawks' : st.mode === 'full' ? 'Full checkride' : 'Quick check';
    const kind = st.kind ? ` · ${e(kindLabel(st.kind))}` : '';
    return `${what}: ${st.done || 0} of ${st.total || 0}${kind}`;
  }

  function kindLabel(kind) {
    const k = data && data.ratings.kinds.find(x => x.kind === kind);
    return k ? k.label : kind;
  }

  function ratings() {
    const kinds = data.ratings.kinds;
    if (!kinds.length) return '';
    const t = data.thresholds;
    let html = `<div class="settings-section"><div class="settings-section-title">Ratings by kind of work</div>
      <div class="cr-hint">Rated at ${t.rated} and above, on at least ${t.minCases} cases. Select a row to see the cases.</div>`;
    for (const k of kinds) {
      const open = openKind === k.kind;
      const provisional = k.n > 0 && k.level === 'unrated';
      const meta = k.n
        ? `${k.passed} of ${k.n} matched${provisional ? `, needs ${t.minCases} cases for a rating` : ''}${k.cases > k.n ? ` · ${k.cases - k.n} more not flown` : ''}`
        : k.cases < t.minCases ? `${plural(k.cases, 'case')} in your history, needs ${t.minCases}` : `${plural(k.cases, 'case')}, not flown yet`;
      html += `<button class="cr-kind${open ? ' open' : ''}" onclick="window.Checkride.toggleKind('${k.kind}')" aria-expanded="${open}">
        <span class="cr-kind-name">${e(k.label)}</span>
        <span class="cr-bar"><span class="cr-bar-fill cr-${k.level}" style="width:${k.score === null ? 0 : k.score}%"></span><span class="cr-bar-mark" style="left:${t.rated}%"></span></span>
        <span class="cr-kind-score">${k.score === null ? '–' : k.score}</span>
        ${chip(k.level, provisional ? 'Provisional' : undefined)}
        <span class="cr-kind-meta">${meta}</span>
      </button>`;
      if (open) html += cases(k.kind);
    }
    return html + '</div>';
  }

  function cases(kind) {
    const list = kindCases[kind];
    if (!list) return '<div class="cr-cases"><div class="spinner" style="margin:10px auto"></div></div>';
    if (!list.length) return '<div class="cr-cases"><div class="cr-hint">No cases of this kind in the test set.</div></div>';
    // What went wrong first, then what was not flown, then what passed.
    const rank = (c) => (c.pass === false ? 0 : c.pass === null ? 1 : 2);
    const sorted = list.slice().sort((a, b) => rank(a) - rank(b) || (a.score || 0) - (b.score || 0));
    const shown = sorted.slice(0, 20);
    let html = '<div class="cr-cases">';
    for (const c of shown) {
      html += `<div class="cr-case">
        <div class="cr-case-task">${e(c.task || '(no request text)')}</div>
        <div class="cr-line"><span class="cr-tag">Accepted</span><span>${step(c.expected[0] || '')}${c.expected.length > 1 ? ` <span class="cr-more">+${c.expected.length - 1}</span>` : ''}</span></div>
        ${c.did === null
    ? '<div class="cr-line"><span class="cr-tag">This model</span><span class="cr-dim">not flown yet</span></div>'
    : `<div class="cr-line"><span class="cr-tag">This model</span><span>${step(c.did)}</span><span class="cr-case-score ${c.pass ? 'cr-rated' : 'cr-low'}">${c.score}</span></div>`}
        <div class="cr-case-foot">${e(SOURCE_NAME[c.source] || c.source)}${c.at ? ' · ' + e(PRE.timeAgo(c.at)) : ''}${c.steps ? ` · after ${plural(c.steps, 'earlier step')}` : ''}</div>
      </div>`;
    }
    if (sorted.length > shown.length) html += `<div class="cr-hint">${sorted.length - shown.length} more not shown.</div>`;
    return html + '</div>';
  }

  function squawks() {
    const list = data.squawks || [];
    const testable = list.filter(s => s.testable).length;
    const st = data.status || {};
    let html = `<div class="settings-section"><div class="cr-section-head">
      <div class="settings-section-title">Squawks</div>
      ${testable ? `<button class="btn btn-ghost btn-sm" onclick="window.Checkride.run('squawks')" ${busy || st.active ? 'disabled' : ''}>Retest</button>` : ''}
    </div>
    <div class="cr-hint">A squawk is a correction you gave, kept as a test: the step you objected to must not come back.
      PRE finds them in your sessions; the flag on any reply adds one by hand.</div>`;
    if (!list.length) {
      return html + '<div class="cr-empty">No squawks yet.</div></div>';
    }
    const order = { open: 0, untested: 1, untestable: 2, cleared: 3 };
    const sorted = list.slice().sort((a, b) => order[a.status] - order[b.status] || String(b.at || '').localeCompare(String(a.at || '')));
    for (const s of sorted) {
      const state = s.status === 'open' ? chip('low', 'Open')
        : s.status === 'cleared' ? chip('rated', 'Cleared')
          : s.status === 'untested' ? chip('unrated', 'Not retested') : chip('unrated', 'Note only');
      html += `<div class="cr-squawk cr-squawk-${s.status}">
        <div class="cr-squawk-head">${state}
          <span class="cr-squawk-kind">${e(s.label)}${s.origin === 'flagged' ? ' · flagged by you' : ''}${s.at ? ' · ' + e(PRE.timeAgo(s.at)) : ''}</span>
          <button class="cr-x" title="Dismiss this squawk" aria-label="Dismiss this squawk" onclick="window.Checkride.dismiss('${e(s.id)}')">×</button>
        </div>
        ${s.task ? `<div class="cr-case-task">${e(s.task)}</div>` : ''}
        ${s.note ? `<div class="cr-squawk-note">${e(s.note)}</div>` : ''}
        ${s.wrong ? `<div class="cr-line"><span class="cr-tag">It did</span><span>${step(s.wrong)}</span></div>` : ''}
        ${s.right ? `<div class="cr-line"><span class="cr-tag">You wanted</span><span>${step(s.right)}</span></div>` : ''}
        ${s.mustNotRepeat ? '<div class="cr-line"><span class="cr-tag">Test</span><span>that step must not come back</span></div>' : ''}
        ${s.attempts ? `<div class="cr-line"><span class="cr-tag">Now</span><span>${step(s.did)}<span class="cr-dim"> · ${e(VERDICT[s.verdict] || s.verdict)}, ${s.passes} of ${s.attempts}</span></span></div>` : ''}
        ${s.status === 'untestable' ? '<div class="cr-hint">No corrected step was recorded for this one, so it cannot be replayed. It stays here as a note.</div>' : ''}
      </div>`;
    }
    return html + '</div>';
  }

  function models() {
    const others = (data.models || []).filter(m => !m.current);
    const candidates = (loaded || []).filter(m => !m.current);
    let html = `<div class="settings-section"><div class="settings-section-title">Other models</div>
      <div class="cr-hint">The same cases, flown by another model. Checkride only uses models your model server already has loaded; it never loads one itself.</div>`;
    for (const m of others) {
      let line = 'No cases in common with the model in use yet.';
      if (m.shared) {
        const ahead = m.shared.theirs - m.shared.mine;
        line = `${m.shared.theirs} against ${m.shared.mine} for the model in use, on ${plural(m.shared.n, 'shared case')}`
          + ` · ${ahead > 0 ? 'ahead' : ahead < 0 ? 'behind' : 'level'}${m.shared.kindsTotal ? `, better at ${m.shared.kindsWon} of ${plural(m.shared.kindsTotal, 'kind')} of work` : ''}`;
      }
      html += `<div class="cr-model">
        <div class="cr-model-top"><span class="cr-model-name" title="${e(m.key)}">${e(m.label)}</span>
          <span class="cr-model-score">${m.overall === null ? '–' : m.overall}</span></div>
        <div class="cr-model-line">${e(line)}${m.local ? '' : ' · not on this machine'}</div>
      </div>`;
    }
    if (loaded === null) {
      html += '<div class="cr-hint">Looking for loaded models…</div>';
    } else if (!candidates.length) {
      html += '<div class="cr-empty">No other model is loaded right now.</div>';
    } else {
      html += `<div class="cr-row">
        <select id="cr-model-pick" class="cr-select" aria-label="Model to test">
          ${candidates.map((m, i) => `<option value="${i}">${e(m.label)}${m.ctx ? ` (${Math.round(m.ctx / 1000)}K window)` : ''}</option>`).join('')}
        </select>
        <button class="btn btn-ghost btn-sm" onclick="window.Checkride.testModel()" ${busy || (data.status || {}).active ? 'disabled' : ''}>Test it</button>
      </div>`;
    }
    return html + '</div>';
  }

  function sources() {
    const s = data.sources;
    const row = (key, name, detail, on, found) => `<div class="cr-setting">
      <div class="cr-setting-text"><div class="cr-setting-name">${name}</div>
        <div class="cr-setting-desc">${detail} ${found ? `${plural(found, 'file')} found.` : 'None found on this machine.'}</div></div>
      ${toggle(`cr-src-${key}`, on, `window.Checkride.setSource('${key}', this.checked)`, name)}
    </div>`;
    const c = data.cases;
    const from = Object.entries(c.bySource || {}).map(([k, n]) => `${n} from ${SOURCE_NAME[k] || k}`).join(', ');
    return `<div class="settings-section"><div class="cr-section-head">
        <div class="settings-section-title">History it is tested on</div>
        <button class="btn btn-ghost btn-sm" onclick="window.Checkride.build()" ${busy || (data.status || {}).active ? 'disabled' : ''}>Read again</button>
      </div>
      <div class="cr-hint">${c.total ? `${plural(c.total, 'case')} in the test set${from ? ` (${e(from)})` : ''}${c.built ? `, read ${e(PRE.timeAgo(c.built))}` : ''}.` : 'No test set yet.'}
        Everything is read and replayed on this machine.</div>
      ${row('pre', 'PRE sessions', 'Your conversations here.', s.pre.on, s.pre.found)}
      ${row('claude_code', 'Claude Code transcripts', 'Coding sessions from Claude Code, steps mapped to PRE\'s tools.', s.claude_code.on, s.claude_code.found)}
      ${row('codex', 'Codex sessions', 'Coding sessions from Codex, steps mapped to PRE\'s tools.', s.codex.on, s.codex.found)}
    </div>`;
  }

  function settings() {
    const c = data.config;
    const hours = Array.from({ length: 24 }, (_, h) => `<option value="${h}" ${h === c.nightly.hour ? 'selected' : ''}>${String(h).padStart(2, '0')}:00</option>`).join('');
    const num = (id, value, handler, min, max) => `<input type="number" id="${id}" class="cr-num" value="${value}" min="${min}" max="${max}" onchange="${handler}">`;
    return `<div class="settings-section"><div class="settings-section-title">What the ratings do</div>
      <div class="cr-setting">
        <div class="cr-setting-text"><div class="cr-setting-name">Nightly checkride</div>
          <div class="cr-setting-desc">A full checkride at <select class="cr-select cr-inline" aria-label="Hour of the nightly run" onchange="window.Checkride.set({ nightly: { hour: Number(this.value) } })">${hours}</select>
            while you are not using the model. The result waits on the welcome screen.</div></div>
        ${toggle('cr-nightly', c.nightly.enabled, 'window.Checkride.set({ nightly: { enabled: this.checked } })', 'Nightly checkride')}
      </div>
      <div class="cr-setting">
        <div class="cr-setting-text"><div class="cr-setting-name">Ask first where not rated</div>
          <div class="cr-setting-desc">Before a shell command or a file change of a kind this model has no rating for, or rates below
            ${num('cr-ask-below', c.ask_first.below, 'window.Checkride.set({ ask_first: { below: Number(this.value) } })', 1, 100)}, PRE asks you.</div></div>
        ${toggle('cr-ask', c.ask_first.enabled, 'window.Checkride.set({ ask_first: { enabled: this.checked } })', 'Ask first where not rated')}
      </div>
      <div class="cr-setting${data.frontier ? '' : ' cr-setting-off'}">
        <div class="cr-setting-text"><div class="cr-setting-name">Hand off low-rated work</div>
          <div class="cr-setting-desc">${data.frontier
    ? `Requests about a kind of work rated below ${num('cr-hand-below', c.hand_off.below, 'window.Checkride.set({ hand_off: { below: Number(this.value) } })', 1, 100)} go to the frontier tier.`
    : 'Needs the frontier tier, which is set up under Settings, Multi-Model Router.'}</div></div>
        ${data.frontier || c.hand_off.enabled ? toggle('cr-hand', c.hand_off.enabled, 'window.Checkride.set({ hand_off: { enabled: this.checked } })', 'Hand off low-rated work') : ''}
      </div>
      <div class="cr-setting">
        <div class="cr-setting-text"><div class="cr-setting-name">Allow testing models that are not on this machine</div>
          <div class="cr-setting-desc">A checkride sends parts of your past sessions to the model it tests. Off, only models on this machine or network can be tested.</div></div>
        ${toggle('cr-remote', c.allow_remote, 'window.Checkride.set({ allow_remote: this.checked })', 'Allow testing models that are not on this machine')}
      </div>
      <div class="cr-setting">
        <div class="cr-setting-text"><div class="cr-setting-name">How many cases</div>
          <div class="cr-setting-desc">Quick check ${num('cr-quick', c.quick_sample, 'window.Checkride.set({ quick_sample: Number(this.value) })', 4, 60)}
            · full checkride ${num('cr-full', c.full_sample, 'window.Checkride.set({ full_sample: Number(this.value) })', 10, 300)}</div></div>
      </div>
    </div>`;
  }

  function entryLine(x) {
    const what = x.mode === 'squawks' ? 'Squawk retest' : x.mode === 'full' ? 'Full checkride' : 'Quick check';
    const parts = [];
    if (x.mode !== 'squawks' && x.overall !== null && x.overall !== undefined) parts.push(`rated ${x.overall}`);
    if (x.scored) parts.push(plural(x.scored, 'case'));
    if (x.cleared && x.cleared.length) parts.push(`${plural(x.cleared.length, 'squawk')} cleared`);
    if (x.open && x.open.length) parts.push(`${x.open.length} still open`);
    if (x.skipped) parts.push(`${x.skipped} skipped`);
    if (x.cancelled) parts.push('stopped early');
    return { what: (x.nightly ? 'Nightly: ' : '') + what, parts };
  }

  function logbook() {
    const list = data.logbook || [];
    if (!list.length) return '';
    let html = '<div class="settings-section"><div class="settings-section-title">Logbook</div>';
    for (const x of list) {
      const { what, parts } = entryLine(x);
      html += `<div class="cr-log">
        <div class="cr-log-top"><span class="cr-log-what">${e(what)}</span><span class="cr-log-when">${e(when(x.at))}</span></div>
        <div class="cr-log-line">${e(x.model && x.model.label ? x.model.label : '')}${parts.length ? ' · ' + e(parts.join(' · ')) : ''} ${x.mode !== 'squawks' ? delta(x) : ''}</div>
        ${x.skipNote ? `<div class="cr-hint">${e(x.skipNote)}</div>` : ''}
      </div>`;
    }
    return html + '</div>';
  }

  // ── The strip above the tiles ──

  function paintStrip() {
    const strip = document.getElementById('checkride-strip');
    if (!strip) return;
    const state = document.getElementById('checkride-strip-state');
    const fill = document.getElementById('checkride-strip-fill');
    const b = brief;
    strip.classList.toggle('active', isShowing());
    strip.classList.remove('cr-rated', 'cr-marginal', 'cr-low', 'cr-unrated', 'running');
    if (!b) { state.textContent = ''; return; }
    const st = b.status || {};
    if (st.active) {
      strip.classList.add('running');
      state.textContent = `${st.done || 0} of ${st.total || 0}`;
      if (fill) fill.style.width = (st.total ? Math.round((st.done / st.total) * 100) : 0) + '%';
      strip.title = 'Checkride under way';
      return;
    }
    if (fill) fill.style.width = '0%';
    strip.classList.add('cr-' + b.level);
    if (b.overall === null) {
      state.textContent = 'Not flown yet';
      strip.title = 'Checkride: rate this model on your own past work';
    } else {
      const open = b.squawks.open;
      state.innerHTML = `${open ? `<span class="checkride-strip-squawks">${plural(open, 'squawk')}</span>` : ''}<span class="checkride-strip-num">${b.overall}</span>`;
      strip.title = `Checkride: ${e(b.model.label)} is rated ${b.overall} of 100 on ${plural(b.n, 'case')} from your history`
        + (open ? `, ${plural(open, 'open squawk')}` : '');
    }
  }

  // ── The logbook card on the welcome screen ──

  function paintWelcome() {
    const host = document.getElementById('welcome-logbook');
    if (!host) return;
    const x = brief && brief.unseen;
    if (!x || (brief.status && brief.status.active)) { host.innerHTML = ''; return; }
    const { what, parts } = entryLine(x);
    const moved = (x.kinds || []).filter(k => k.change && k.changeClear)
      .sort((a, b) => Math.abs(b.change) - Math.abs(a.change)).slice(0, 4);
    // Nothing moved (or a first run): show where the model stands instead.
    const standing = moved.length ? [] : (x.kinds || []).filter(k => k.level !== 'unrated').slice(0, 5);
    const cleared = (x.cleared || []).slice(0, 2);
    host.innerHTML = `<div class="welcome-logbook-card">
      <div class="welcome-logbook-head">
        <span class="welcome-logbook-title">Checkride logbook</span>
        <span class="welcome-logbook-when">${e(what)} · ${e(PRE.timeAgo(x.at))}</span>
        <button class="cr-x" title="Mark as read" aria-label="Mark as read" onclick="window.Checkride.seen()">×</button>
      </div>
      <div class="welcome-logbook-body">
        ${x.mode !== 'squawks' && x.overall !== null && x.overall !== undefined
    ? `<div class="welcome-logbook-score"><span class="welcome-logbook-num">${x.overall}</span>${delta(x)}</div>` : ''}
        <div class="welcome-logbook-text">
          <div>${e(x.model && x.model.label ? x.model.label : 'This model')}${parts.length ? ' · ' + e(parts.join(' · ')) : ''}</div>
          ${moved.length ? `<div class="welcome-logbook-kinds">${moved.map(k => `<span>${e(k.label)} ${k.score} ${delta(k)}</span>`).join('')}</div>` : ''}
          ${standing.length ? `<div class="welcome-logbook-kinds">${standing.map(k => `<span>${e(k.label)} ${k.score}</span>`).join('')}</div>` : ''}
          ${cleared.map(s => `<div class="welcome-logbook-cleared">Cleared: ${e(s.note || s.task || 'a correction you gave')}</div>`).join('')}
        </div>
      </div>
      <button class="btn btn-ghost btn-sm" onclick="window.Checkride.open()">Open the logbook</button>
    </div>`;
  }

  // ── Actions ──

  async function act(name, fn) {
    busy = name;
    notice = null;
    paint();
    try { await fn(); } catch (err) { notice = { kind: 'error', text: err.message }; }
    busy = '';
    await load();
  }

  function open() {
    PRE.openPanel(TITLE, () => {});
    paint();
    load();
    if (loaded === null) loadModels();
    if (brief && brief.unseen) seen();
  }

  async function loadModels() {
    try { loaded = (await api('/models')).models || []; } catch { loaded = []; }
    paint();
  }

  const run = (mode, model) => act('run', () => api('/run', 'POST', { mode, model: model || null }));
  const stop = () => act('stop', () => api('/stop', 'POST'));
  const build = () => act('build', async () => {
    const r = await api('/build', 'POST');
    for (const k of Object.keys(kindCases)) delete kindCases[k];
    notice = { kind: 'info', text: `Read your history: ${plural(r.cases.total, 'case')} and ${plural(r.cases.squawks, 'squawk')}.` };
  });

  function testModel() {
    const pick = document.getElementById('cr-model-pick');
    const list = (loaded || []).filter(m => !m.current);
    const m = pick && list[Number(pick.value)];
    if (m) run('quick', m.key);
  }

  async function set(change) {
    try {
      const r = await api('/config', 'POST', change);
      if (data) data.config = r.config;
      notice = null;
    } catch (err) { notice = { kind: 'error', text: err.message }; }
    await load();
  }

  const setSource = (key, on) => set({ sources: { [key]: on } });

  async function toggleKind(kind) {
    openKind = openKind === kind ? null : kind;
    paint();
    if (!openKind) return;
    try { kindCases[kind] = (await api('/kind/' + encodeURIComponent(kind))).cases || []; } catch { kindCases[kind] = []; }
    paint();
  }

  async function dismiss(id) {
    try { await api('/squawks/' + encodeURIComponent(id), 'DELETE'); } catch (err) { notice = { kind: 'error', text: err.message }; }
    await load();
  }

  async function seen() {
    try { await api('/logbook/seen', 'POST'); } catch { /* it will be offered again */ }
    if (brief) brief.unseen = null;
    paintWelcome();
  }

  // ── The flag on a reply ──

  /**
   * "This reply was wrong": a small form under the reply's header.
   * @param {HTMLElement} msgEl - the reply
   * @param {string} text - what the reply said
   * @param {HTMLElement} [btn] - the flag that was pressed
   */
  function flag(msgEl, text, btn) {
    if (!msgEl) return;
    const existing = msgEl.querySelector('.squawk-form');
    if (existing) { existing.remove(); return; }

    const form = document.createElement('form');
    form.className = 'squawk-form';
    const noteId = 'squawk-note-' + Date.now();
    form.innerHTML = `<label class="squawk-form-label" for="${noteId}">Log a squawk: what should PRE have done instead?</label>
      <div class="squawk-form-row">
        <input type="text" id="${noteId}" class="squawk-form-input" maxlength="600" placeholder="Optional, in your own words" autocomplete="off">
        <button type="submit" class="btn btn-primary btn-sm">Log squawk</button>
        <button type="button" class="btn btn-ghost btn-sm" data-cancel>Cancel</button>
      </div>
      <label class="squawk-form-check"><input type="checkbox" data-step> The step PRE took was the mistake: test that it does not come back</label>
      <div class="squawk-form-hint">Your next message, if it corrects this reply, shows a checkride the right step. Without one, this is kept as a note.</div>`;
    const input = form.querySelector('input');
    form.querySelector('[data-cancel]').addEventListener('click', () => form.remove());
    form.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') { ev.preventDefault(); form.remove(); } });
    form.addEventListener('submit', async (ev) => {
      ev.preventDefault();
      const submit = form.querySelector('[type="submit"]');
      submit.disabled = true;
      // The request this reply answered: the nearest "You" message above it.
      let request = '';
      for (let el = msgEl.previousElementSibling; el; el = el.previousElementSibling) {
        if (el.classList && el.classList.contains('message') && el.classList.contains('user')) {
          const c = el.querySelector('.message-content');
          request = c ? c.textContent : '';
          break;
        }
      }
      try {
        const r = await api('/squawks', 'POST', {
          session: PRE.emit('getCurrentSession') || 'web:general',
          match: String(text || '').slice(0, 400),
          request: request.slice(0, 400),
          note: input.value.trim(),
          step: form.querySelector('[data-step]').checked,
        });
        form.remove();
        if (btn) { btn.classList.add('flagged'); btn.title = 'Squawk logged'; }
        const sq = r.squawk || {};
        PRE.toast(!sq.testable ? 'Squawk logged as a note.'
          : sq.mustNotRepeat ? 'Squawk logged. The next checkride tests that this step does not come back.'
            : 'Squawk logged. The next checkride tests for it.', 'success');
        loadBrief();
        if (isShowing()) load();
      } catch (err) {
        submit.disabled = false;
        PRE.toast(`Could not log the squawk: ${err.message}`, 'error');
      }
    });
    const header = msgEl.querySelector('.message-header');
    if (header && header.nextSibling) msgEl.insertBefore(form, header.nextSibling);
    else msgEl.appendChild(form);
    input.focus();
  }

  // ── Events from the server ──

  function onEvent(msg) {
    if (!msg) return;
    if (msg.phase === 'running') {
      const st = { active: true, mode: msg.mode, done: msg.done, total: msg.total, kind: msg.kind, model: msg.model };
      if (brief) brief.status = { ...(brief.status || {}), ...st };
      paintStrip();
      paintWelcome();
      if (isShowing() && data) {
        const fill = document.getElementById('cr-progress-fill');
        const text = document.getElementById('cr-progress-text');
        data.status = { ...(data.status || {}), ...st };
        if (fill && text) {
          fill.style.width = (st.total ? Math.round((st.done / st.total) * 100) : 0) + '%';
          text.innerHTML = progressText(data.status);
        } else paint();
      }
      return;
    }
    if (msg.phase === 'complete' || msg.phase === 'failed' || msg.phase === 'cancelled') {
      for (const k of Object.keys(kindCases)) delete kindCases[k];
      if (isShowing()) {
        load().then(() => { if (openKind) toggleKindRefresh(); });
        // Read while it happened: no need for the welcome card.
        if (msg.phase === 'complete') seen();
      } else {
        loadBrief();
        if (msg.phase === 'complete' && typeof msg.overall === 'number') {
          PRE.toast(`Checkride complete: rated ${msg.overall} of 100.`, 'success');
        } else if (msg.phase === 'complete') {
          PRE.toast(`Squawk retest complete: ${msg.cleared || 0} cleared, ${msg.open || 0} still open.`, 'success');
        } else if (msg.phase === 'failed') {
          PRE.toast(`Checkride stopped: ${msg.message || 'the run failed'}`, 'error', 7000);
        }
      }
      return;
    }
    // building, built, squawk
    if (isShowing()) load(); else loadBrief();
  }

  async function toggleKindRefresh() {
    const kind = openKind;
    if (!kind) return;
    try { kindCases[kind] = (await api('/kind/' + encodeURIComponent(kind))).cases || []; } catch { kindCases[kind] = []; }
    paint();
  }

  // ── Wiring ──

  document.addEventListener('DOMContentLoaded', () => {
    const strip = document.getElementById('checkride-strip');
    if (strip) {
      strip.addEventListener('click', () => {
        if (isShowing()) { PRE.closePanel(); paintStrip(); } else { open(); paintStrip(); }
      });
    }
    const close = document.getElementById('panel-close');
    if (close) close.addEventListener('click', () => setTimeout(paintStrip, 0));
    loadBrief();
  });

  window.Checkride = {
    open, run, stop, build, testModel, set, setSource, toggleKind, dismiss, seen, flag, onEvent,
    refreshWelcome: paintWelcome,
  };
})();
