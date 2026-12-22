// PRE Web GUI — client-side auth bootstrap.
//
// When the server runs with PRE_REQUIRE_AUTH=1, every /api and /mcp request plus
// the WebSocket must carry the install token. The launchers open the GUI with the
// token in the URL fragment (#token=...) — never sent to the server, never in the
// served HTML, so it doesn't leak to other local processes. We cache it in
// sessionStorage, attach it to fetch + WebSocket, and fall back to a paste gate
// if a request comes back 401 with no cached token.
//
// When auth is OFF (default), no token is present and everything below is a no-op.

(() => {
  const KEY = 'pre_auth_token';

  // 1. Capture a token handed to us via the URL fragment, then scrub it from the
  //    address bar/history so it isn't shoulder-surfed or copied by accident.
  try {
    const hash = location.hash || '';
    const m = hash.match(/[#&]token=([^&]+)/);
    if (m) {
      sessionStorage.setItem(KEY, decodeURIComponent(m[1]));
      history.replaceState(null, '', location.pathname + location.search);
    }
  } catch (_e) {}

  function token() {
    try { return sessionStorage.getItem(KEY) || ''; } catch (_e) { return ''; }
  }

  function setToken(t) {
    try { sessionStorage.setItem(KEY, t); } catch (_e) {}
  }

  // 2. Attach the token to same-origin /api and /mcp requests.
  const origFetch = window.fetch.bind(window);
  window.fetch = (input, init = {}) => {
    try {
      const url = typeof input === 'string' ? input : (input && input.url) || '';
      const t = token();
      if (t && (url.startsWith('/api') || url.startsWith('/mcp') ||
                url.startsWith(location.origin + '/api') || url.startsWith(location.origin + '/mcp'))) {
        const headers = new Headers((init && init.headers) || (typeof input !== 'string' && input.headers) || {});
        if (!headers.has('Authorization')) headers.set('Authorization', 'Bearer ' + t);
        init = { ...init, headers };
      }
    } catch (_e) {}
    return origFetch(input, init).then((res) => {
      if (res && res.status === 401) showGate();
      return res;
    });
  };

  // 3. WebSocket helper: append ?token= so the browser (which can't set WS
  //    headers) authenticates the upgrade.
  function wsUrl() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const base = `${protocol}//${location.host}`;
    const t = token();
    return t ? `${base}/?token=${encodeURIComponent(t)}` : base;
  }

  // 4. Paste gate — shown only if the server rejects us and we have no token
  //    (e.g. the user navigated here manually instead of via a launcher).
  let gateShown = false;
  function showGate() {
    if (gateShown) return;
    gateShown = true;
    const overlay = document.createElement('div');
    overlay.id = 'pre-auth-gate';
    overlay.style.cssText =
      'position:fixed;inset:0;z-index:99999;display:flex;align-items:center;justify-content:center;' +
      'background:rgba(0,0,0,0.6);backdrop-filter:blur(4px);';
    overlay.innerHTML =
      '<div style="background:var(--bg,#1a1a2e);color:var(--text,#eee);padding:28px 32px;border-radius:12px;' +
      'max-width:440px;width:90%;box-shadow:0 12px 48px rgba(0,0,0,.5);font-family:system-ui,sans-serif;">' +
      '<h2 style="margin:0 0 8px;font-size:18px;">PRE is locked</h2>' +
      '<p style="margin:0 0 16px;font-size:13px;opacity:.8;line-height:1.5;">This server requires an auth token. ' +
      'Find it in your terminal at startup, or run <code>cat ~/.pre/auth-token</code>, and paste it below.</p>' +
      '<input id="pre-auth-input" type="password" placeholder="Paste token" autocomplete="off" ' +
      'style="width:100%;box-sizing:border-box;padding:10px 12px;border-radius:8px;border:1px solid var(--border,#444);' +
      'background:var(--bg-elev,#12121f);color:inherit;font-size:14px;margin-bottom:12px;" />' +
      '<button id="pre-auth-submit" style="width:100%;padding:10px;border:none;border-radius:8px;cursor:pointer;' +
      'background:var(--accent,#4f8cff);color:#fff;font-size:14px;font-weight:600;">Unlock</button></div>';
    document.body.appendChild(overlay);
    const input = overlay.querySelector('#pre-auth-input');
    const submit = () => {
      const v = (input.value || '').trim();
      if (v) { setToken(v); location.reload(); }
    };
    overlay.querySelector('#pre-auth-submit').addEventListener('click', submit);
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') submit(); });
    input.focus();
  }

  window.PreAuth = { token, setToken, wsUrl, showGate };
})();
