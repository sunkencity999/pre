// Runs before every test file.
//
// web_fetch reads pages through the stealth-siphon library when it is
// installed, but Jest's module loader cannot load that library (ES-module
// dependencies). Tests therefore use the built-in fetch unless they say
// otherwise; the library path is tested in a child Node process by
// test/web-fetch-reader.test.js.
if (process.env.PRE_SIPHON === undefined) process.env.PRE_SIPHON = '0';

// web_search spaces its requests to the search engine; tests need not wait.
if (process.env.PRE_SEARCH_GAP_MS === undefined) process.env.PRE_SEARCH_GAP_MS = '0';

// The desktop tools (computer, screenshot, windows, clipboard…) are offered
// only where there is a screen session. A CI runner on Linux has none, and
// tests that drive those tools substitute the programs behind them anyway, so
// every run pretends to be an ordinary desktop install: a display on Linux,
// and not a container. Tests about a machine with no screen say so themselves
// (PRE_DESKTOP=0, PRE_IN_CONTAINER=1).
if (process.platform === 'linux' && !process.env.DISPLAY && !process.env.WAYLAND_DISPLAY) process.env.DISPLAY = ':99';
if (process.env.PRE_IN_CONTAINER === undefined) process.env.PRE_IN_CONTAINER = '0';
