// PRE — PRE Buddy (robot) control panel.
//
// One panel for the whole robot: Start/Stop the host daemon, see connection
// status, and (once connected) tune LED / volume / animations / character.
// The sidebar button appears when pre-buddy is installed on this host (the
// server reports it via buddy_daemon_status); settings changes send
// buddy_control, which the daemon forwards to the robot over BLE. Chosen
// values persist in localStorage so the panel reflects your last setup.
(() => {
  const COLORS = ['auto', 'blue', 'green', 'amber', 'red', 'white', 'cyan', 'purple', 'yellow', 'off'];
  const CHARACTERS = ['sage', 'sprout', 'sentinel'];
  const DEFAULTS = {
    led_color: 'auto', led_brightness: 180, volume: 100,
    idle_anim: true, thinking_anim: true, boot_chime: true, character: 'sage',
  };

  function load() {
    try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem('pre-buddy-settings') || '{}') }; }
    catch { return { ...DEFAULTS }; }
  }
  let settings = load();
  let connected = false;     // robot BLE-connected (panel controls live)
  let daemonRunning = false; // host daemon process alive
  let installed = false;     // pre-buddy present on this host

  function persist() { localStorage.setItem('pre-buddy-settings', JSON.stringify(settings)); }
  function update(patch) {
    Object.assign(settings, patch); persist();
    WS.send({ type: 'buddy_control', settings: patch });
  }
  function isOpen() {
    const t = document.getElementById('panel-title');
    return t && t.textContent === 'PRE Buddy';
  }
  function refresh() { if (isOpen()) render(document.getElementById('panel-content')); }
  function showBtn() {
    const b = document.getElementById('buddy-btn');
    if (b) b.classList.toggle('hidden', !(installed || connected || daemonRunning));
  }

  function row(label, controlHtml) {
    return `<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:12px">
      <span style="font-size:0.85rem;color:var(--text)">${label}</span>${controlHtml}</div>`;
  }

  function render(container) {
    if (!container) return;
    const dot = connected ? 'var(--success,#10b981)' : (daemonRunning ? 'var(--warning,#f59e0b)' : 'var(--text-muted)');
    const statusText = connected ? 'Connected' : (daemonRunning ? 'Searching for robot…' : 'Stopped');
    const startStop = daemonRunning
      ? '<button class="btn btn-sm btn-danger" onclick="window.Buddy.stop()">Stop</button>'
      : '<button class="btn btn-sm btn-primary" onclick="window.Buddy.start()">Start PRE Buddy</button>';

    let html = '<div class="settings-section">';
    html += `<div style="display:flex;align-items:center;justify-content:space-between;gap:12px">
        <span style="display:flex;align-items:center;gap:8px;font-size:0.9rem">
          <span style="width:9px;height:9px;border-radius:50%;background:${dot}"></span>${statusText}</span>
        ${startStop}</div>`;
    if (!installed) {
      html += '<p style="color:var(--text-muted);font-size:0.8rem;margin-top:8px">pre-buddy not found on this host. Set <code>PRE_BUDDY_DIR</code> if it lives elsewhere.</p>';
    } else if (daemonRunning && !connected) {
      html += '<p style="color:var(--text-muted);font-size:0.8rem;margin-top:8px">Daemon running — power on the robot and it will connect automatically.</p>';
    } else if (!daemonRunning) {
      html += '<p style="color:var(--text-muted);font-size:0.8rem;margin-top:8px">Start the daemon to talk to the robot ("Hi, ESP") and adjust it here.</p>';
    }
    html += '</div>';

    // Settings — only meaningful once the robot is connected.
    if (connected) {
      const opt = (v, cur) => `<option value="${v}"${v === cur ? ' selected' : ''}>${v}</option>`;
      const sel = (id, vals, cur) =>
        `<select id="${id}" onchange="window.Buddy._onSelect('${id}', this.value)" style="padding:6px 8px;background:var(--surface);border:1px solid var(--border);border-radius:6px;color:var(--text);font-size:0.85rem;text-transform:capitalize">${vals.map(v => opt(v, cur)).join('')}</select>`;
      const slider = (id, val, max) =>
        `<span style="display:flex;align-items:center;gap:8px"><input id="${id}" type="range" min="0" max="${max}" value="${val}" onchange="window.Buddy._onSlide('${id}', this.value)" style="width:120px"><span id="${id}-val" style="font-size:0.8rem;color:var(--text-muted);width:32px;text-align:right">${val}</span></span>`;
      const toggle = (id, on) =>
        `<input id="${id}" type="checkbox"${on ? ' checked' : ''} onchange="window.Buddy._onToggle('${id}', this.checked)" style="width:16px;height:16px;cursor:pointer">`;

      html += '<div class="settings-section"><div class="settings-section-title">Appearance</div>';
      html += row('LED ring color', sel('buddy-led_color', COLORS, settings.led_color));
      html += row('LED brightness', slider('buddy-led_brightness', settings.led_brightness, 255));
      html += '</div>';
      html += '<div class="settings-section"><div class="settings-section-title">Sound</div>';
      html += row('Volume', slider('buddy-volume', settings.volume, 100));
      html += row('Boot chime', toggle('buddy-boot_chime', settings.boot_chime));
      html += '</div>';
      html += '<div class="settings-section"><div class="settings-section-title">Behavior</div>';
      html += row('Idle head-sway', toggle('buddy-idle_anim', settings.idle_anim));
      html += row('“Thinking” animation', toggle('buddy-thinking_anim', settings.thinking_anim));
      html += '</div>';
      html += '<div class="settings-section"><div class="settings-section-title">Character</div>';
      html += row('Personality', sel('buddy-character', CHARACTERS, settings.character));
      html += '</div>';
    }
    container.innerHTML = html;
  }

  const btn = document.getElementById('buddy-btn');
  if (btn) btn.addEventListener('click', () => render(PRE.openPanel('PRE Buddy')));

  window.Buddy = {
    onStatus(msg) { connected = !!msg.connected; showBtn(); refresh(); },
    onDaemonStatus(msg) {
      daemonRunning = !!msg.running;
      installed = !!msg.installed;
      showBtn(); refresh();
    },
    start() { WS.send({ type: 'buddy_daemon_start' }); },
    stop() { WS.send({ type: 'buddy_daemon_stop' }); connected = false; },
    _onSelect(id, value) { update({ [id.replace('buddy-', '')]: value }); },
    _onToggle(id, checked) { update({ [id.replace('buddy-', '')]: checked }); },
    _onSlide(id, value) {
      const n = parseInt(value, 10);
      const el = document.getElementById(id + '-val'); if (el) el.textContent = n;
      update({ [id.replace('buddy-', '')]: n });
    },
  };
})();
