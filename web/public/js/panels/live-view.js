// PRE Web GUI — Live View
//
// Shows what PRE sees and does while it operates a desktop app (computer
// tool) or the headless browser: the latest picture of the window, a marker
// on the element it just acted on, and the steps so far. Opens by itself when
// such a run starts, and offers Stop.
//
// Fed by app.js from three WebSocket events:
//   tool_call / tool_result   → the step list
//   browser_screenshot        → the picture (+ highlight rectangle or click point)

window.LiveView = (() => {
  const TITLE = 'Live View';
  const WATCHED = new Set(['computer', 'browser', 'screenshot']);
  const MAX_STEPS = 80;

  const state = {
    steps: [],          // { id, tool, label, status: running|done|error|skipped, result, started, ms }
    shot: null,         // { src, highlight, point, app, message }
    running: false,
    waiting: false,     // a confirmation dialog is open
    dismissed: false,   // the user closed the panel during this run
    app: '',
    desktop: null,      // /api/status → desktop: { where: local|host|none, os, label, reason, bridge }
  };

  const esc = (t) => PRE.escapeHtml(String(t == null ? '' : t));
  const panelEl = () => document.getElementById('right-panel');
  const isShowing = () => {
    const panel = panelEl();
    const title = document.getElementById('panel-title');
    return !!panel && !panel.classList.contains('hidden') && !!title && title.textContent === TITLE;
  };
  const otherPanelOpen = () => {
    const panel = panelEl();
    return !!panel && !panel.classList.contains('hidden') && !isShowing();
  };

  function labelFor(msg) {
    const args = msg.args || {};
    // Chat is a top-level const, not a window property
    if (typeof Chat !== 'undefined' && typeof Chat.describeToolCall === 'function') {
      const text = Chat.describeToolCall(msg.name, args);
      if (text) return msg.name === 'computer' ? text : `${msg.name}: ${text}`;
    }
    return args.action ? `${msg.name}: ${args.action}` : msg.name;
  }

  // ── Rendering ──

  function statusPill() {
    if (state.waiting) return '<span class="lv-pill lv-pill-waiting">Waiting for you</span>';
    if (state.running) return '<span class="lv-pill lv-pill-working">Working</span>';
    if (state.steps.length) return '<span class="lv-pill lv-pill-idle">Finished</span>';
    return '<span class="lv-pill lv-pill-idle">Idle</span>';
  }

  function stepIcon(status) {
    if (status === 'running') return '<span class="lv-step-icon lv-spin" aria-label="running"></span>';
    if (status === 'error') return '<span class="lv-step-icon lv-icon-error" aria-label="failed">!</span>';
    if (status === 'skipped') return '<span class="lv-step-icon lv-icon-skipped" aria-label="skipped">–</span>';
    return '<span class="lv-step-icon lv-icon-done" aria-label="done">✓</span>';
  }

  function stepsHtml() {
    if (!state.steps.length) return '';
    const items = state.steps.map((s, i) => `
      <li class="lv-step lv-step-${s.status}">
        ${stepIcon(s.status)}
        <div class="lv-step-main">
          <div class="lv-step-label">${esc(s.label)}</div>
          ${s.result ? `<div class="lv-step-result">${esc(s.result)}</div>` : ''}
        </div>
        <span class="lv-step-meta">${s.ms != null ? PRE.formatDuration(s.ms) : i + 1}</span>
      </li>`).join('');
    return `<div class="lv-section-title">Steps <span>${state.steps.length}</span></div><ol class="lv-steps">${items}</ol>`;
  }

  function screenHtml() {
    if (!state.shot) {
      return `
        <div class="lv-screen lv-screen-empty">
          <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="4" width="20" height="13" rx="2"/><path d="M8 21h8M12 17v4"/></svg>
          <div>${state.running ? 'Waiting for the first picture…' : 'Nothing to watch yet'}</div>
        </div>`;
    }
    return `
      <div class="lv-screen">
        <div class="lv-frame">
          <img class="lv-image" alt="What PRE sees" src="${state.shot.src}">
          <div class="lv-highlight hidden"></div>
          <div class="lv-point hidden"></div>
        </div>
      </div>
      ${state.shot.message ? `<div class="lv-caption">${esc(state.shot.message)}</div>` : ''}`;
  }

  // What to try, in the words of the computer PRE would operate.
  const EXAMPLES = {
    macos: [
      'Open Calculator and work out 18% of 2,450',
      'Open TextEdit, start a new document and write a haiku about fog',
      'Look at the frontmost app and tell me what its menus offer',
    ],
    windows: [
      'Open Calculator and work out 18% of 2,450',
      'Open Notepad and write a haiku about fog',
      'Look at the window in front and tell me what its menus offer',
    ],
    linux: [
      'Open the calculator and work out 18% of 2,450',
      'Open the text editor and write a haiku about fog',
      'Look at the window in front and tell me what its menus offer',
    ],
  };

  /** One line saying which desktop PRE has — or why it has none. */
  function desktopNote() {
    const d = state.desktop;
    if (!d) return '';
    if (d.where === 'host') {
      return `<p class="lv-desktop lv-desktop-host">Desktop: <strong>${esc(d.label || 'your computer')}</strong>, through the host bridge. PRE itself runs in a container; what it does on screen happens on your computer.</p>`;
    }
    if (d.where === 'none') {
      const waiting = d.bridge && d.bridge.configured;
      return `<p class="lv-desktop lv-desktop-none"><strong>No desktop to watch.</strong> ${esc(sentence(d.reason || 'This PRE has no screen'))}</p>`
        + (waiting
          ? '<p class="lv-desktop-how">Start the helper on your computer: <code>pre-host-bridge</code> (or <code>pre-host-bridge --install</code> to start it at login). <code>pre-host-bridge --status</code> says what is missing.</p>'
          : (d.container
            ? '<p class="lv-desktop-how">To let this PRE see and operate your computer, set up the <strong>host bridge</strong>: a small helper that runs on your computer. On a holon deck: install the deck with <code>--desktop</code>.</p>'
            : ''));
    }
    return '';
  }

  function sentence(text) {
    const t = String(text || '').trim();
    if (!t) return '';
    return `${t.charAt(0).toUpperCase()}${t.slice(1)}${/[.!?]$/.test(t) ? '' : '.'}`;
  }

  function emptyHelp() {
    if (state.steps.length || state.running) return '';
    const d = state.desktop;
    if (d && d.where === 'none') {
      return `
      <div class="lv-help">
        ${desktopNote()}
        <p>The headless browser still works here: ask PRE to open a web page and this panel shows what it sees.</p>
      </div>`;
    }
    const examples = EXAMPLES[(d && d.os) || window.PRE_PLATFORM] || EXAMPLES.macos;
    return `
      <div class="lv-help">
        ${desktopNote()}
        <p>When PRE operates an app for you, this panel shows what it sees and each step it takes. It reads the app's own buttons, fields and menus, so it can act on them by name.</p>
        <div class="lv-section-title">Try asking</div>
        ${examples.map((e) => `<button class="lv-example" data-prompt="${esc(e)}">${esc(e)}</button>`).join('')}
      </div>`;
  }

  function html() {
    return `
      <div class="lv">
        <div class="lv-bar">
          ${statusPill()}
          <span class="lv-app">${esc(state.app)}</span>
          ${state.running ? '<button class="btn btn-danger btn-sm lv-stop">Stop</button>' : ''}
        </div>
        ${screenHtml()}
        ${emptyHelp()}
        ${stepsHtml()}
        <div class="lv-note">Risky steps — delete, send, pay, passwords — always ask you first. To halt everything at once, press Stop or push the pointer into the top-left corner of the screen.</div>
      </div>`;
  }

  function placeMarkers(root) {
    const img = root.querySelector('.lv-image');
    if (!img || !state.shot) return;
    const apply = () => {
      const w = img.naturalWidth;
      const h = img.naturalHeight;
      if (!w || !h) return;
      const box = root.querySelector('.lv-highlight');
      const dot = root.querySelector('.lv-point');
      const hl = state.shot.highlight;
      if (box && Array.isArray(hl) && hl.length >= 4) {
        box.style.left = `${(hl[0] / w) * 100}%`;
        box.style.top = `${(hl[1] / h) * 100}%`;
        box.style.width = `${(hl[2] / w) * 100}%`;
        box.style.height = `${(hl[3] / h) * 100}%`;
        box.classList.remove('hidden');
      }
      const pt = state.shot.point;
      if (dot && Array.isArray(pt) && pt.length >= 2) {
        dot.style.left = `${(pt[0] / w) * 100}%`;
        dot.style.top = `${(pt[1] / h) * 100}%`;
        dot.classList.remove('hidden');
      }
    };
    if (img.complete) apply();
    else img.addEventListener('load', apply, { once: true });
  }

  function render(content) {
    const target = content || document.getElementById('panel-content');
    if (!target) return;
    target.innerHTML = html();
    placeMarkers(target);
    const list = target.querySelector('.lv-steps');
    if (list) list.scrollTop = list.scrollHeight;
    const stop = target.querySelector('.lv-stop');
    if (stop) {
      stop.addEventListener('click', () => {
        const btn = document.getElementById('stop-btn');
        if (btn && !btn.classList.contains('hidden')) btn.click();
      });
    }
    target.querySelectorAll('.lv-example').forEach((el) => {
      el.addEventListener('click', () => {
        const input = document.getElementById('chat-input');
        if (!input) return;
        input.value = el.dataset.prompt;
        input.dispatchEvent(new Event('input', { bubbles: true }));
        input.focus();
      });
    });
  }

  function refresh() {
    const tile = document.getElementById('live-view-btn');
    if (tile) {
      tile.classList.toggle('busy', state.running);
      tile.classList.toggle('active', isShowing());
    }
    if (isShowing()) render();
  }

  function open() {
    state.dismissed = false;
    PRE.openPanel(TITLE, render);
    refresh();
  }

  // ── Events from the tool loop ──

  function onToolCall(msg) {
    if (!msg || !WATCHED.has(msg.name)) return;
    if (!state.running) {
      // A new run: start a fresh step list, keep the last picture until a new one arrives.
      state.running = true;
      state.steps = [];
      state.dismissed = false;
    }
    state.steps.push({ id: msg.id, tool: msg.name, label: labelFor(msg), status: 'running', result: '', started: Date.now(), ms: null });
    if (state.steps.length > MAX_STEPS) state.steps.splice(0, state.steps.length - MAX_STEPS);
    if (msg.args && msg.args.app) state.app = String(msg.args.app);
    // Open by itself — but never take over a panel the user is using, and not
    // on a narrow window, where the panel would cover the conversation (the
    // dot on the Live View tile shows that something is happening).
    const roomy = window.innerWidth >= 900;
    if (!isShowing() && !state.dismissed && !otherPanelOpen() && roomy) open();
    else refresh();
  }

  function onToolResult(msg) {
    if (!msg) return;
    const step = state.steps.find((s) => s.id === msg.id);
    if (!step) return;
    const output = String(msg.output || '');
    step.ms = Date.now() - step.started;
    if (msg.status === 'skipped' || msg.status === 'cancelled') step.status = 'skipped';
    else if (msg.status === 'blocked' || msg.failed === true || /^Error(?: [^:\n]{1,60})?:/.test(output)) step.status = 'error';
    else step.status = 'done';
    // First line only: the outline that follows is for the model.
    let first = output.split('\n')[0].trim();
    if (first.startsWith('{')) {
      try { first = JSON.parse(output).message || ''; } catch { first = ''; }
    }
    step.result = first.replace(/^Error:\s*/, '').replace(/^Error (?=[^:\n]{1,60}:)/, '').slice(0, 160);
    refresh();
  }

  function onScreenshot(msg) {
    if (!msg || !msg.screenshot) return;
    const src = msg.screenshot.startsWith('data:') ? msg.screenshot : `data:image/png;base64,${msg.screenshot}`;
    state.shot = { src, highlight: msg.highlight || null, point: msg.point || null, message: msg.message || '' };
    if (msg.app) state.app = String(msg.app);
    refresh();
  }

  function onDone() {
    if (!state.running) return;
    state.running = false;
    state.waiting = false;
    for (const s of state.steps) if (s.status === 'running') s.status = 'skipped';
    refresh();
  }

  function setWaiting(waiting) {
    state.waiting = !!waiting;
    refresh();
  }

  // ── Wiring ──

  document.addEventListener('DOMContentLoaded', () => {
    const btn = document.getElementById('live-view-btn');
    if (btn) {
      btn.addEventListener('click', () => {
        if (isShowing()) { PRE.closePanel(); state.dismissed = true; refresh(); } else open();
      });
    }
    // Closing the panel mid-run means "don't pop back up".
    const close = document.getElementById('panel-close');
    if (close) {
      close.addEventListener('click', () => {
        if (state.running) state.dismissed = true;
        setTimeout(refresh, 0);
      });
    }
  });

  /** Where the desktop is, from /api/status or a desktop_status event. */
  function setDesktop(desktop) {
    if (!desktop || typeof desktop !== 'object') return;
    state.desktop = desktop;
    refresh();
  }

  return { open, onToolCall, onToolResult, onScreenshot, onDone, setWaiting, setDesktop, _state: state };
})();
