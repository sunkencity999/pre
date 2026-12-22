// PRE — Live Plan panel (task-state)
// Shows the model's current plan + hard constraints as a live checklist that
// ticks off in real time, and lets the user steer it: check items done, add,
// or remove steps/constraints. Every edit POSTs to /api/task-state, which the
// harness re-injects into the model's context on its next turn — so the plan is
// a shared control surface between the user and the agent.
(() => {
  let lastState = null; // last rendered state, for local edits before POST

  function sess() { return PRE.emit('getCurrentSession') || 'web:general'; }

  async function openPanel() {
    const content = PRE.openPanel('Live Plan');
    try {
      const res = await fetch(`/api/task-state?session=${encodeURIComponent(sess())}`);
      const data = await res.json();
      render(content, data.state, data.enabled);
    } catch {
      content.innerHTML = '<p style="color:var(--danger,#ef4444)">Failed to load the plan.</p>';
    }
  }

  function _items(list) {
    return (Array.isArray(list) ? list : []).map(x =>
      typeof x === 'string' ? { text: x, done: false } : { text: String(x.text || ''), done: !!x.done });
  }

  function render(container, state, enabled) {
    lastState = state ? { task: state.task || '', steps: _items(state.steps), constraints: _items(state.constraints) } : null;
    const e = PRE.escapeHtml;
    let html = '';

    if (enabled === false) {
      html += '<div class="settings-section" style="border-left:3px solid #f59e0b;padding-left:12px">'
        + '<div style="font-size:0.82rem;color:var(--text-muted,#94a3b8)">Task tracking is <b>off</b>. Ask your admin to set <code>PRE_TASK_STATE=1</code> so PRE records and follows a plan. You can still sketch one here.</div></div>';
    }

    if (!lastState || (!lastState.steps.length && !lastState.constraints.length && !lastState.task)) {
      html += '<div class="settings-section"><div style="font-size:0.85rem;color:var(--text-muted,#94a3b8);line-height:1.5">'
        + 'No active plan for this session yet. On a multi-step task, PRE records its plan and constraints here and ticks them off as it works — and you can edit them live to steer it.</div>'
        + '<button class="btn btn-primary btn-sm" style="margin-top:12px" onclick="window.TaskState.seed()">Start a plan</button></div>';
      container.innerHTML = html;
      return;
    }

    const doneS = lastState.steps.filter(s => s.done).length;
    const doneC = lastState.constraints.filter(c => c.done).length;
    const total = lastState.steps.length + lastState.constraints.length;
    const doneAll = doneS + doneC;
    const pct = total ? Math.round((doneAll / total) * 100) : 0;

    html += '<div class="settings-section">';
    if (lastState.task) html += `<div class="settings-section-title" style="margin-bottom:6px">${e(lastState.task)}</div>`;
    html += `<div style="height:6px;background:var(--border,#334155);border-radius:3px;overflow:hidden;margin:8px 0 4px">
      <div style="height:100%;width:${pct}%;background:#10b981;transition:width .3s ease"></div></div>
      <div style="font-size:0.75rem;color:var(--text-muted,#94a3b8)">${doneAll}/${total} done — ${doneS}/${lastState.steps.length} steps, ${doneC}/${lastState.constraints.length} constraints</div>`;
    html += '</div>';

    html += section('Steps', 'steps', lastState.steps, e);
    html += section('Constraints', 'constraints', lastState.constraints, e);

    html += '<div class="settings-section" style="display:flex;gap:8px;justify-content:flex-end;border-top:1px solid var(--border,#334155);padding-top:12px">'
      + '<button class="btn btn-ghost btn-sm" onclick="window.TaskState.clearAll()">Clear plan</button></div>';

    container.innerHTML = html;
  }

  function section(label, kind, items, e) {
    let h = `<div class="settings-section"><div class="settings-section-title">${label}</div>`;
    items.forEach((it, i) => {
      h += `<div class="connection-card" style="display:flex;align-items:flex-start;gap:8px;padding:8px 10px">
        <input type="checkbox" ${it.done ? 'checked' : ''} onchange="window.TaskState.toggle('${kind}',${i})" style="margin-top:2px;cursor:pointer">
        <span style="flex:1;font-size:0.84rem;line-height:1.4;${it.done ? 'text-decoration:line-through;color:var(--text-muted,#94a3b8)' : ''}">${e(it.text)}</span>
        <button class="btn btn-ghost btn-sm" title="Remove" onclick="window.TaskState.remove('${kind}',${i})" style="padding:0 6px;color:var(--text-muted,#94a3b8)">×</button>
      </div>`;
    });
    h += `<div style="display:flex;gap:8px;margin-top:8px">
      <input id="ts-add-${kind}" type="text" placeholder="Add ${kind === 'steps' ? 'a step' : 'a constraint'}…" style="flex:1;padding:6px 9px;background:var(--surface,#0f172a);border:1px solid var(--border,#334155);border-radius:6px;color:var(--text,#e2e8f0);font-size:0.82rem" onkeydown="if(event.key==='Enter')window.TaskState.add('${kind}')">
      <button class="btn btn-primary btn-sm" onclick="window.TaskState.add('${kind}')">Add</button></div></div>`;
    return h;
  }

  async function _post() {
    if (!lastState) lastState = { task: '', steps: [], constraints: [] };
    try {
      await fetch('/api/task-state', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session: sess(), task: lastState.task, steps: lastState.steps, constraints: lastState.constraints }),
      });
      // The server broadcasts task_state → onUpdate re-renders. No manual redraw.
    } catch { PRE.toast('Failed to save plan edit', 'error'); }
  }

  window.TaskState = {
    onUpdate(msg) {
      if (msg.sessionId !== sess()) return; // not the session we're viewing
      const panel = document.getElementById('right-panel');
      const title = document.getElementById('panel-title');
      if (!panel || panel.classList.contains('hidden') || !title || title.textContent !== 'Live Plan') return;
      render(document.getElementById('panel-content'), msg.state, true);
    },
    toggle(kind, i) { if (lastState && lastState[kind][i]) { lastState[kind][i].done = !lastState[kind][i].done; _post(); } },
    remove(kind, i) { if (lastState) { lastState[kind].splice(i, 1); _post(); } },
    add(kind) {
      const input = document.getElementById(`ts-add-${kind}`);
      const text = input && input.value.trim();
      if (!text) return;
      if (!lastState) lastState = { task: '', steps: [], constraints: [] };
      lastState[kind].push({ text, done: false });
      input.value = '';
      _post();
    },
    seed() { lastState = { task: '', steps: [], constraints: [] }; render(document.getElementById('panel-content'), lastState, true); },
    async clearAll() {
      try { await fetch(`/api/task-state?session=${encodeURIComponent(sess())}`, { method: 'DELETE' }); }
      catch { PRE.toast('Failed to clear plan', 'error'); }
    },
  };

  const btn = document.getElementById('task-state-btn');
  if (btn) btn.addEventListener('click', () => PRE.togglePanel('Live Plan', openPanel));
})();
