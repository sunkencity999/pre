// PRE Web GUI — Shared state, utilities, and panel helpers
// Loaded before app.js and panel modules

window.PRE = (() => {
  // ── Shared utilities ──

  function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }

  function formatTime(isoString) {
    if (!isoString) return '';
    const d = new Date(isoString);
    const now = new Date();
    const diff = now - d;
    if (diff < 60000) return 'just now';
    if (diff < 3600000) return `${Math.floor(diff / 60000)}m ago`;
    if (diff < 86400000) return `${Math.floor(diff / 3600000)}h ago`;
    return d.toLocaleDateString();
  }

  function formatDuration(ms) {
    if (ms < 1000) return `${ms}ms`;
    if (ms < 60000) return `${(ms / 1000).toFixed(1)}s`;
    if (ms < 3600000) return `${Math.floor(ms / 60000)}m ${Math.floor((ms % 60000) / 1000)}s`;
    return `${Math.floor(ms / 3600000)}h ${Math.floor((ms % 3600000) / 60000)}m`;
  }

  function timeAgo(ts) {
    if (!ts) return '';
    const diff = Date.now() - new Date(ts).getTime();
    if (diff < 60000) return 'just now';
    if (diff < 3600000) return `${Math.floor(diff / 60000)}m ago`;
    if (diff < 86400000) return `${Math.floor(diff / 3600000)}h ago`;
    return `${Math.floor(diff / 86400000)}d ago`;
  }

  // ── Right panel helpers ──

  function openPanel(title, renderFn) {
    const panel = document.getElementById('right-panel');
    const titleEl = document.getElementById('panel-title');
    const content = document.getElementById('panel-content');
    titleEl.textContent = title;
    panel.classList.remove('hidden');
    content.innerHTML = '<div class="spinner" style="margin:20px auto"></div>';
    if (renderFn) renderFn(content);
    return content;
  }

  function closePanel() {
    document.getElementById('right-panel').classList.add('hidden');
  }

  /** Open a panel, or close it if that same panel is already showing. */
  function togglePanel(title, renderFn) {
    const panel = document.getElementById('right-panel');
    const titleEl = document.getElementById('panel-title');
    if (panel && !panel.classList.contains('hidden') && titleEl && titleEl.textContent === title) {
      closePanel();
      return null;
    }
    return openPanel(title, renderFn);
  }

  /** A short message in the corner. kind: 'info' | 'success' | 'error'. */
  function toast(message, kind = 'info', ms = 4000) {
    let stack = document.querySelector('.toast-stack');
    if (!stack) {
      stack = document.createElement('div');
      stack.className = 'toast-stack';
      stack.setAttribute('role', 'status');
      stack.setAttribute('aria-live', 'polite');
      document.body.appendChild(stack);
    }
    const el = document.createElement('div');
    el.className = `toast${kind === 'error' ? ' toast-error' : kind === 'success' ? ' toast-success' : ''}`;
    el.textContent = String(message);
    stack.appendChild(el);
    setTimeout(() => {
      el.classList.add('leaving');
      setTimeout(() => el.remove(), 260);
    }, ms);
    return el;
  }

  // ── Shared state accessors ──
  // These are populated by app.js on boot. Panel modules call these
  // to interact with core app state without reaching into closures.

  const callbacks = {};

  function on(event, fn) {
    callbacks[event] = fn;
  }

  function emit(event, ...args) {
    if (callbacks[event]) return callbacks[event](...args);
  }

  return {
    escapeHtml,
    formatTime,
    formatDuration,
    timeAgo,
    openPanel,
    closePanel,
    togglePanel,
    toast,
    // Event bus for cross-module communication
    on,
    emit,
  };
})();
