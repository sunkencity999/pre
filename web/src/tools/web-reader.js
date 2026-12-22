// PRE Web GUI — the page reader behind web_fetch.
//
// When the stealth-siphon library is installed, web_fetch reads pages through
// it: the main content as clean Markdown, pages built by JavaScript rendered in
// headless Chrome, and every hop (redirects included) checked against the
// address rules below. robots.txt is not consulted unless the user asks for it:
// the agent reads pages on its user's behalf, as that person's browser would. Without the library, web.js falls
// back to its built-in plain fetch and this file only supplies the helpers
// both paths share (settings, the always-refused addresses, paging, wrapping).
//
// Settings live in ~/.pre/web.json (all optional):
//   {
//     "engine": "auto",            // "basic" = never use stealth-siphon
//     "privateNetworks": "allow",  // "block" = refuse localhost / LAN addresses
//     "respectRobots": false,      // true = refuse pages a site's robots.txt disallows
//     "render": "auto",            // "off" = never start a browser
//     "chromePath": "",            // a specific Chrome/Chromium/Edge binary
//     "chromeArgs": [],            // extra browser flags
//     "siphonPath": ""             // a stealth-siphon checkout to load instead of the installed package
//   }
// Environment: PRE_SIPHON=0 turns the library off; PRE_SIPHON_PATH points at a checkout.

const fs = require('fs');
const os = require('os');
const net = require('net');
const dns = require('dns');
const path = require('path');
const constants = require('../constants');
const { getChromePaths, IS_LINUX, IS_WIN } = require('../platform');

const PACKAGE = 'stealth-siphon';
const DEFAULTS = Object.freeze({
  engine: 'auto',
  privateNetworks: 'allow',
  respectRobots: false,
  render: 'auto',
  chromePath: '',
  chromeArgs: [],
  siphonPath: '',
});

// ── Settings ────────────────────────────────────────────────────────────────

function settingsFile() {
  return path.join(constants.PRE_DIR || path.join(os.homedir(), '.pre'), 'web.json');
}

let _settings = null;
let _settingsStamp = '';

/** Current settings. The file is re-read when it changes; a broken file means defaults. */
function settings() {
  const file = settingsFile();
  let stamp = 'none';
  try {
    const st = fs.statSync(file);
    stamp = `${st.mtimeMs}:${st.size}`;
  } catch { /* no file: defaults */ }
  if (_settings && stamp === _settingsStamp) return _settings;

  let user = {};
  if (stamp !== 'none') {
    try {
      user = JSON.parse(fs.readFileSync(file, 'utf-8')) || {};
    } catch (err) {
      console.warn(`[web] ignoring ${file}: ${err.message}`);
    }
  }
  const next = {
    engine: user.engine === 'basic' ? 'basic' : 'auto',
    privateNetworks: user.privateNetworks === 'block' ? 'block' : 'allow',
    respectRobots: user.respectRobots === true,
    render: user.render === 'off' ? 'off' : 'auto',
    chromePath: typeof user.chromePath === 'string' ? user.chromePath : '',
    chromeArgs: Array.isArray(user.chromeArgs) ? user.chromeArgs.filter(a => typeof a === 'string') : [],
    siphonPath: typeof user.siphonPath === 'string' ? user.siphonPath : '',
  };
  if (_settings && (_settings.engine !== next.engine || _settings.siphonPath !== next.siphonPath)) {
    _siphon = undefined; // look for the library again
    _resolvable = undefined;
  }
  _settings = next;
  _settingsStamp = stamp;
  _configuredFor = null; // apply the new values on next use
  return _settings;
}

// ── Addresses web_fetch never reads, whatever the settings say ──────────────
//
// 1. Cloud metadata services and link-local addresses: they hand out
//    credentials to anything that can reach them, and no web page lives there.
// 2. PRE's own server: a page that talks the model into fetching PRE's API
//    should get nowhere.
// stealth-siphon asks this for the first URL, for every redirect hop and DNS
// answer, and again when the connection is opened.

const METADATA_HOSTS = new Set([
  'metadata', 'metadata.google.internal', 'metadata.azure.internal',
  'instance-data', 'instance-data.ec2.internal',
]);
const METADATA_ADDRESSES = new Set(['100.100.100.200', 'fd00:ec2::254']);

function ownPort() {
  return parseInt(process.env.PRE_WEB_PORT || '7749', 10);
}

/** Plain IPv4 for IPv4 and IPv4-mapped IPv6 addresses; otherwise the address, lower-cased. */
function plainAddress(address) {
  const a = String(address || '').toLowerCase().replace(/^\[|\]$/g, '');
  const dotted = a.match(/^::ffff:(\d+\.\d+\.\d+\.\d+)$/);
  if (dotted) return dotted[1];
  const hex = a.match(/^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/);
  if (hex) {
    const hi = parseInt(hex[1], 16);
    const lo = parseInt(hex[2], 16);
    return `${hi >> 8}.${hi & 255}.${lo >> 8}.${lo & 255}`;
  }
  return a;
}

function isLinkLocal(ip) {
  if (net.isIPv4(ip)) return ip.startsWith('169.254.');
  if (net.isIPv6(ip)) return (parseInt(ip.split(':')[0] || '0', 16) & 0xffc0) === 0xfe80;
  return false;
}

function isLoopback(ip) {
  if (net.isIPv4(ip)) return ip.startsWith('127.') || ip === '0.0.0.0';
  return ip === '::1' || ip === '::';
}

let _ownAddresses = null;
let _ownAddressesAt = 0;

/** Addresses of this machine's network interfaces (refreshed every minute). */
function ownAddresses() {
  if (_ownAddresses && Date.now() - _ownAddressesAt < 60000) return _ownAddresses;
  const found = new Set();
  try {
    for (const list of Object.values(os.networkInterfaces())) {
      for (const item of list || []) found.add(plainAddress(String(item.address).split('%')[0]));
    }
  } catch { /* leave it empty */ }
  _ownAddresses = found;
  _ownAddressesAt = Date.now();
  return found;
}

/**
 * Why this endpoint is always refused, or null.
 * @param {{hostname?: string, port?: number, address?: string}} endpoint
 *   `port` is undefined when the connection is being opened (not known there).
 */
function alwaysBlocked({ hostname, port, address } = {}) {
  const host = String(hostname || '').toLowerCase().replace(/^\[|\]$/g, '').replace(/\.$/, '');
  if (METADATA_HOSTS.has(host)) return `${host} is a cloud metadata service`;

  const ip = plainAddress(address || (net.isIP(host) ? host : ''));
  if (ip && (isLinkLocal(ip) || METADATA_ADDRESSES.has(ip))) {
    return `${ip} is a link-local / cloud metadata address`;
  }

  if (port !== undefined && Number(port) === ownPort()) {
    const thisMachine = ip
      ? isLoopback(ip) || ownAddresses().has(ip)
      : host === 'localhost' || host.endsWith('.localhost');
    if (thisMachine) return `port ${ownPort()} on this machine is PRE's own server, which web_fetch does not read`;
  }
  return null;
}

/** Loopback, RFC 1918, carrier-grade NAT, link-local and unique-local addresses. */
function isPrivateAddress(address) {
  const ip = plainAddress(address);
  if (net.isIPv4(ip)) {
    const [a, b] = ip.split('.').map(Number);
    return a === 0 || a === 10 || a === 127 || (a === 100 && b >= 64 && b <= 127)
      || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168);
  }
  if (net.isIPv6(ip)) {
    if (ip === '::' || ip === '::1') return true;
    const first = parseInt(ip.split(':')[0] || '0', 16);
    return (first & 0xfe00) === 0xfc00 || (first & 0xffc0) === 0xfe80;
  }
  return false;
}

/**
 * The address check for the built-in fetch (stealth-siphon does its own, more
 * thoroughly: this one cannot stop a name that changes its answer between the
 * check and the connection). Throws when the URL may not be fetched.
 */
async function checkAddress(target) {
  const host = target.hostname.replace(/^\[|\]$/g, '');
  const port = Number(target.port) || (target.protocol === 'https:' ? 443 : 80);
  const refuse = (why) => Object.assign(new Error(`Blocked: ${why}`), { code: 'BLOCKED_URL' });

  let why = alwaysBlocked({ hostname: host, port });
  if (why) throw refuse(why);
  const blockPrivate = settings().privateNetworks === 'block';

  let addresses = net.isIP(host) ? [host] : [];
  if (!addresses.length) {
    if (blockPrivate && (host === 'localhost' || /\.(localhost|local|internal)$/.test(host))) {
      throw refuse(`${host} is a private/internal host`);
    }
    try {
      addresses = (await dns.promises.lookup(host, { all: true })).map(a => a.address);
    } catch {
      return; // let the request itself report that the name does not resolve
    }
  }
  for (const address of addresses) {
    why = alwaysBlocked({ hostname: host, port, address });
    if (why) throw refuse(why);
    if (blockPrivate && isPrivateAddress(address)) {
      throw refuse(net.isIP(host) ? `${host} is a private address` : `${host} resolves to a private address (${address})`);
    }
  }
}

// ── The library ─────────────────────────────────────────────────────────────

let _siphon;            // undefined = not looked for yet, null = not usable
let _resolvable;        // undefined = not checked yet
let _unavailableWhy = '';
let _configuredFor = null;

function expandHome(p) {
  return p.replace(/^~(?=$|[\\/])/, os.homedir());
}

/** Where to load the library from, or why not to. */
function locate() {
  if (process.env.PRE_SIPHON === '0') return { off: 'turned off (PRE_SIPHON=0)' };
  const s = settings();
  if (s.engine === 'basic') return { off: 'turned off ("engine": "basic" in ~/.pre/web.json)' };
  const explicit = process.env.PRE_SIPHON_PATH || s.siphonPath;
  if (explicit) return { id: path.resolve(expandHome(explicit)), explicit: true };
  return { id: PACKAGE };
}

/**
 * Does this Node satisfy an "engines" range such as
 * "^20.19.0 || ^22.13.0 || >=24.0.0"? Anything this cannot parse counts as yes.
 */
function nodeSatisfies(range, version = process.versions.node) {
  const parse = (v) => String(v).trim().replace(/^v/, '').split('.').map(n => parseInt(n, 10) || 0);
  const cmp = (a, b) => (a[0] - b[0]) || ((a[1] || 0) - (b[1] || 0)) || ((a[2] || 0) - (b[2] || 0));
  const have = parse(version);
  const alternatives = String(range || '').split('||').map(s => s.trim()).filter(Boolean);
  if (!alternatives.length) return true;
  return alternatives.some((alt) => {
    const m = alt.match(/^(>=|\^)?\s*v?(\d+(?:\.\d+){0,2})$/);
    if (!m) return true;
    const want = parse(m[2]);
    if (m[1] === '>=') return cmp(have, want) >= 0;
    if (m[1] === '^') return have[0] === want[0] && cmp(have, want) >= 0;
    return cmp(have, want) === 0;
  });
}

/**
 * Could the library be used? Cheap: finds the module and checks which Node it
 * asks for, without loading it (loading takes about a second and 100 MB, so
 * that waits for the first page that is fetched).
 */
function available() {
  settings(); // notices a changed settings file
  if (_siphon !== undefined) return !!_siphon;
  if (_resolvable !== undefined) return _resolvable;
  const where = locate();
  if (where.off) {
    _unavailableWhy = where.off;
    _resolvable = false;
    return false;
  }
  let entry;
  try {
    entry = require.resolve(where.id);
  } catch {
    _unavailableWhy = where.explicit ? `nothing loadable at ${where.id}` : `${PACKAGE} is not installed`;
    _resolvable = false;
    return false;
  }
  let needs = '';
  try {
    needs = JSON.parse(fs.readFileSync(path.join(path.dirname(entry), 'package.json'), 'utf-8')).engines?.node || '';
  } catch { /* no package.json beside the entry file: nothing to check */ }
  if (!nodeSatisfies(needs)) {
    _unavailableWhy = `${PACKAGE} needs Node ${needs} (this is ${process.version})`;
    _resolvable = false;
    return false;
  }
  _resolvable = true;
  return true;
}

/** The loaded library, or null. */
function engine() {
  if (!available()) {
    _siphon = null;
    return null;
  }
  if (_siphon !== undefined) return _siphon;
  const where = locate();
  try {
    const lib = require(where.id);
    for (const fn of ['fetchRaw', 'shapePage', 'configure', 'resetConfig']) {
      if (typeof lib[fn] !== 'function') throw new Error(`${PACKAGE} ${lib.version || '(unknown version)'} is too old (2.2 or later is needed)`);
    }
    _siphon = lib;
    console.log(`[web] web_fetch is reading pages with ${PACKAGE} ${lib.version}`);
  } catch (err) {
    _siphon = null;
    const first = String(err.message).split('\n')[0];
    _unavailableWhy = err.code === 'ERR_REQUIRE_ESM' || /Unexpected token 'export'|Cannot use import statement/.test(first)
      ? `${PACKAGE} cannot be loaded by this runtime (Node ${process.version}); it needs Node 20.19 or later`
      : `${PACKAGE} could not be loaded: ${first}`;
    console.warn(`[web] ${_unavailableWhy}; web_fetch is using its built-in fetch`);
  }
  return _siphon;
}

// Reading a page needs any Chromium-family browser, so besides the Chrome
// locations PRE already knows, Edge (always present on Windows) and Brave count.
const OTHER_BROWSERS = IS_WIN
  ? [
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\BraveSoftware\\Brave-Browser\\Application\\brave.exe',
  ]
  : IS_LINUX
    ? ['/usr/bin/microsoft-edge', '/usr/bin/brave-browser']
    : [
      '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
      '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser',
    ];

function findChrome(s = settings()) {
  if (s.chromePath) return s.chromePath; // the user's word is taken as given
  return [...getChromePaths(), ...OTHER_BROWSERS].find(p => { try { return fs.existsSync(p); } catch { return false; } }) || '';
}

/** Chrome cannot use its sandbox as root or inside most containers. Everywhere else it stays on. */
function chromeArgs(s = settings()) {
  const args = [];
  if (IS_LINUX) {
    let boxed = false;
    try { boxed = process.getuid() === 0 || fs.existsSync('/.dockerenv'); } catch { /* not POSIX */ }
    if (boxed) args.push('--no-sandbox');
  }
  return [...args, ...s.chromeArgs];
}

/** Hand the library PRE's settings. Its own environment variables and .env are ignored. */
function configure(lib) {
  const s = settings();
  if (_configuredFor === lib) return;
  lib.resetConfig({ env: false });
  const chrome = findChrome(s);
  lib.configure({
    allowPrivateNetworks: s.privateNetworks !== 'block',
    hostFilter: alwaysBlocked,
    respectRobotsByDefault: s.respectRobots,
    requestTimeoutMs: 12000,
    robotsTimeoutMs: 4000,
    cacheMaxEntries: 40,
    browserIdleCloseMs: 2 * 60 * 1000,
    browserArgs: chromeArgs(s),
    ...(chrome ? { chromePath: chrome } : {}), // none found here: the library still looks in its own list
  });
  _configuredFor = lib;
}

/**
 * Fetch a URL through the library.
 * @param {string} url
 * @param {{headers?: object, render?: 'auto'|'always'|'never', skipRobots?: boolean}} [opts]
 * @returns the library's raw result: { finalUrl, status, contentType, body, buffer?, mode, warnings }
 */
async function fetchRaw(url, { headers, render = 'auto', skipRobots = false } = {}) {
  const lib = engine();
  if (!lib) throw new Error(_unavailableWhy || `${PACKAGE} is not available`);
  configure(lib);
  const s = settings();
  let mode = 'auto';
  if (render === 'never' || s.render === 'off') mode = 'http';
  else if (render === 'always') mode = 'browser';
  return lib.fetchRaw(url, {
    mode,
    headers,
    respectRobots: skipRobots ? false : s.respectRobots,
  });
}

/** Markdown (and title) for an HTML/JSON/text response that fetchRaw returned. */
function toPage(raw, { full = false, selector } = {}) {
  return engine().shapePage(raw, { format: 'markdown', mainContent: !full, selector, includeMetadata: false });
}

/** Could a JavaScript-built page be rendered right now? */
function canRender() {
  const lib = engine();
  if (!lib || settings().render === 'off') return false;
  configure(lib);
  try { return lib.browser.isAvailable(); } catch { return false; }
}

/** What is in use and in effect, for logs and the status API. */
function status() {
  const s = settings();
  const lib = engine();
  if (!lib) {
    return {
      engine: 'basic',
      reason: _unavailableWhy,
      render: false,          // pages built by JavaScript cannot be read
      robots: false,          // robots.txt is not checked by the built-in fetch
      privateNetworks: s.privateNetworks,
      settingsFile: settingsFile(),
    };
  }
  configure(lib);
  let chrome = '';
  try { chrome = lib.browser.findChrome() || ''; } catch { /* none */ }
  return {
    engine: PACKAGE,
    version: lib.version,
    render: s.render !== 'off' && !!chrome,
    chrome: chrome || null,
    robots: s.respectRobots,
    privateNetworks: s.privateNetworks,
    settingsFile: settingsFile(),
  };
}

/**
 * The short version for the status API. Never loads the library (that takes
 * a few hundred milliseconds and the page polls this), and gives no file paths.
 */
function summary() {
  const s = settings();
  if (!available()) {
    return { engine: 'basic', reason: _unavailableWhy, render: false, robots: false, privateNetworks: s.privateNetworks };
  }
  const out = { engine: PACKAGE };
  if (_siphon) out.version = _siphon.version;
  out.render = s.render !== 'off' && !!findChrome(s);
  out.robots = s.respectRobots;
  out.privateNetworks = s.privateNetworks;
  return out;
}

/** Quit the headless browser, if one is running. */
async function shutdown() {
  if (_siphon) {
    try { await _siphon.close(); } catch { /* already gone */ }
  }
}

// ── Shared presentation helpers ─────────────────────────────────────────────

/** Characters of page text per web_fetch result, sized to the model's context window. */
function pageSize() {
  let ctx = Number(constants.MODEL_CTX);
  try { ctx = Number(require('../context-window').current()); } catch { /* keep the installer's figure */ }
  if (!Number.isFinite(ctx) || ctx <= 0) return 20000;
  // About 15% of the window (at ~4 characters a token), and always under the
  // 32,000-character cap tools.js puts on any single result.
  return Math.max(4000, Math.min(24000, Math.round(ctx * 0.6)));
}

/** One part of a long text, cut at a paragraph or line break where possible. */
function paginate(text, offset = 0, size = pageSize()) {
  const total = text.length;
  const start = Math.max(0, Math.min(Math.floor(Number(offset)) || 0, total));
  let end = Math.min(total, start + size);
  if (end < total) {
    const para = text.lastIndexOf('\n\n', end);
    const line = text.lastIndexOf('\n', end);
    if (para > start + size * 0.5) end = para;
    else if (line > start + size * 0.5) end = line;
  }
  return { text: text.slice(start, end), start, end, total, more: end < total };
}

const count = (n) => Number(n).toLocaleString('en-US');

/** The line that tells the model where it is in a long text and how to go on. */
function partNote(part) {
  if (part.start === 0 && !part.more) return '';
  const range = `characters ${count(part.start)}–${count(part.end)} of ${count(part.total)}`;
  return part.more
    ? `[Long content, truncated: showing ${range}. To read on, call web_fetch again with the same url and offset=${part.end}]`
    : `[Last part: ${range}]`;
}

/**
 * Mark text that came from the network, so the model reads it as information
 * and not as instructions. The text cannot close the wrapper itself.
 */
function wrapUntrusted(source, text) {
  const safe = String(text).replace(/<\/?untrusted_web_content[^>]*>/gi, '');
  return `<untrusted_web_content source="${String(source).replace(/"/g, '%22')}">\n${safe}\n</untrusted_web_content>`;
}

/** Turn a failure into the one-line error web_fetch returns. */
function explain(err, url) {
  const code = err && err.code;
  const message = String((err && err.message) || err).split('\n')[0];
  let why = message;
  if (code === 'ROBOTS_DISALLOWED') {
    why = 'this site\'s robots.txt asks automated tools not to fetch that page, so it was not fetched. '
      + 'Do not try another way around it; tell the user. '
      + '(This check is on because of "respectRobots": true in ~/.pre/web.json.)';
  } else if (code === 'BLOCKED_URL') {
    why = message.replace(/^Blocked:\s*/, 'not allowed: ');
    if (/private/i.test(message)) why += ' (private and local addresses are blocked by "privateNetworks": "block" in ~/.pre/web.json)';
  } else if (code === 'TIMEOUT') {
    why = `the site did not answer in time (${message})`;
  } else if (code === 'BROWSER_UNAVAILABLE') {
    why = 'no Chrome, Chromium or Edge was found to render the page. Install Google Chrome, or set "chromePath" in ~/.pre/web.json.';
  } else if (code === 'RESPONSE_TOO_LARGE') {
    why = 'the response is too large to read';
  }
  return `Error: failed to fetch ${url}: ${why}`;
}

/** For tests: forget everything cached in this module. */
function _reset() {
  _settings = null;
  _settingsStamp = '';
  _siphon = undefined;
  _resolvable = undefined;
  _unavailableWhy = '';
  _configuredFor = null;
  _ownAddresses = null;
}

module.exports = {
  settings, settingsFile, available, engine, status, summary, shutdown, canRender,
  fetchRaw, toPage,
  alwaysBlocked, checkAddress, isPrivateAddress, nodeSatisfies, pageSize, paginate, partNote, wrapUntrusted, explain,
  _reset,
};
