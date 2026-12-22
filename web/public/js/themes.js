// PRE Web GUI — Theme switching (dark / light toggle)

const Themes = (() => {
  const STORAGE_KEY = 'pre-theme';
  const THEMES = [
    { id: 'dark',       name: 'Dark',       icon: '◗' },
    { id: 'light',      name: 'Light',      icon: '◑' },
  ];

  function get() {
    return localStorage.getItem(STORAGE_KEY) || 'dark';
  }

  function set(theme) {
    if (!THEMES.find(t => t.id === theme)) return;
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(STORAGE_KEY, theme);
    updateDropdown();
    updateWindowColour();
  }

  // The title bar of PRE's own window (opened from its icon, or installed from
  // the browser) takes its colour from this tag: keep it the page's background.
  function updateWindowColour() {
    const meta = document.querySelector('meta[name="theme-color"]');
    if (!meta) return;
    const bg = getComputedStyle(document.documentElement).getPropertyValue('--bg').trim();
    if (bg) meta.setAttribute('content', bg);
  }

  function updateDropdown() {
    const btn = document.getElementById('theme-toggle-btn');
    if (!btn) return;
    const next = get() === 'dark' ? 'light' : 'dark';
    btn.title = `Switch to ${next} theme`;
    btn.setAttribute('aria-label', btn.title);
  }

  function init() {
    // Two themes, so one button that flips between them.
    const container = document.querySelector('.theme-switcher');
    if (!container) return;

    container.innerHTML = `
      <button id="theme-toggle-btn" class="theme-toggle-btn" type="button">
        <svg class="theme-icon-sun" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>
        <svg class="theme-icon-moon" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
      </button>
    `;

    // Apply saved theme
    set(get());

    document.getElementById('theme-toggle-btn').addEventListener('click', () => {
      set(get() === 'dark' ? 'light' : 'dark');
    });
  }

  return { init, get, set };
})();
