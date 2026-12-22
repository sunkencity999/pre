// PRE Web GUI — Web tools (web_fetch, web_search)
// web_fetch reads pages through the stealth-siphon library when it is installed
// (clean Markdown, JavaScript-built pages rendered in a headless browser — see
// web-reader.js) and otherwise through Node.js native https. No curl, no shell.

const https = require('https');
const http = require('http');
const fs = require('fs');
const path = require('path');
const { CONNECTIONS_FILE, ARTIFACTS_DIR } = require('../constants');
const { htmlToText } = require('../platform');
const { parseVtt, looksLikeVtt } = require('../vtt');
const reader = require('./web-reader');

// pdf-parse is loaded lazily — it pulls in pdfjs-dist (~2MB) and we'd rather
// not pay that on every server boot when most fetches aren't PDFs.
let _PDFParse = null;
function _loadPdfParse() {
  if (_PDFParse) return _PDFParse;
  _PDFParse = require('pdf-parse').PDFParse;
  return _PDFParse;
}

// PDF magic bytes: every valid PDF starts with "%PDF-" (0x25 0x50 0x44 0x46 0x2D).
// We check both Content-Type and the bytes because servers sometimes mis-label
// (text/html for static .pdf assets is surprisingly common).
function _looksLikePdf(buffer, headers) {
  const ctype = (headers?.['content-type'] || '').toLowerCase();
  if (ctype.includes('application/pdf')) return true;
  if (buffer && buffer.length >= 5 && buffer.slice(0, 5).toString('ascii') === '%PDF-') return true;
  return false;
}

async function _extractPdfText(buffer) {
  const PDFParse = _loadPdfParse();
  const parser = new PDFParse({ data: new Uint8Array(buffer) });
  try {
    const result = await parser.getText();
    let info = null;
    try { info = await parser.getInfo({ parsePageInfo: false }); } catch {}
    return {
      text: (result?.text || '').trim(),
      pages: info?.total || null,
      title: info?.info?.Title || null,
      author: info?.info?.Author || null,
    };
  } finally {
    try { await parser.destroy(); } catch {}
  }
}

function getConnectionKey(name) {
  try {
    const data = JSON.parse(fs.readFileSync(CONNECTIONS_FILE, 'utf-8'));
    switch (name) {
      case 'brave_search': return data.brave_search_key || null;
      case 'github': return data.github_key || null;
      case 'wolfram': return data.wolfram_key || null;
      default: return null;
    }
  } catch {
    return null;
  }
}

const CREDENTIAL_HEADERS = ['authorization', 'cookie', 'proxy-authorization'];

/**
 * Perform an HTTP(S) GET request using Node.js native modules.
 * Follows redirects (up to 5), returns { data, headers, statusCode, finalUrl } or throws.
 * Used by web_search, and by web_fetch when stealth-siphon is not installed.
 */
async function httpGet(url, headers = {}, maxRedirects = 5) {
  let target;
  try { target = new URL(url); } catch { throw new Error(`invalid URL: ${url}`); }
  // Addresses that are never read (cloud metadata, PRE's own server), and
  // private ones when the user has blocked them. Checked on every hop.
  await reader.checkAddress(target);

  return new Promise((resolve, reject) => {
    const mod = target.protocol === 'https:' ? https : http;
    const req = mod.get(url, { headers, timeout: 15000 }, (res) => {
      // Follow redirects
      if ([301, 302, 303, 307, 308].includes(res.statusCode) && res.headers.location) {
        if (maxRedirects <= 0) return reject(new Error('Too many redirects'));
        let next;
        try { next = new URL(res.headers.location, url); } catch { return reject(new Error('Redirect to an invalid URL')); }
        if (!['http:', 'https:'].includes(next.protocol)) return reject(new Error(`Redirect to a ${next.protocol} URL`));
        res.resume();
        // A token is for the host it was sent to; never carry it to another one.
        let nextHeaders = headers;
        if (next.host !== target.host) {
          nextHeaders = {};
          for (const [k, v] of Object.entries(headers)) {
            if (!CREDENTIAL_HEADERS.includes(k.toLowerCase())) nextHeaders[k] = v;
          }
        }
        return resolve(httpGet(next.href, nextHeaders, maxRedirects - 1));
      }
      const chunks = [];
      res.on('data', (chunk) => chunks.push(chunk));
      res.on('end', () => resolve({ data: Buffer.concat(chunks), headers: res.headers, statusCode: res.statusCode, finalUrl: url }));
      res.on('error', reject);
    });
    req.on('error', reject);
    req.on('timeout', () => { req.destroy(); reject(new Error('Request timed out')); });
  });
}

/**
 * Check if a URL points to an image based on its extension.
 */
function isImageUrl(url) {
  const imageExts = /\.(png|jpg|jpeg|gif|webp|svg|bmp|ico)(\?|$)/i;
  return imageExts.test(url);
}

const IMAGE_TYPE_EXT = {
  'image/png': 'png', 'image/jpeg': 'jpg', 'image/gif': 'gif', 'image/webp': 'webp',
  'image/svg+xml': 'svg', 'image/bmp': 'bmp', 'image/x-icon': 'ico', 'image/vnd.microsoft.icon': 'ico',
};

/**
 * Headers for GitHub requests when the user has connected their account.
 * The host is compared exactly: a URL that merely contains "github.com"
 * somewhere must never be sent the token.
 */
function githubHeaders(url) {
  let host;
  try { host = new URL(url).hostname.toLowerCase(); } catch { return {}; }
  const isGithub = host === 'github.com' || host.endsWith('.github.com')
    || host === 'githubusercontent.com' || host.endsWith('.githubusercontent.com');
  if (!isGithub) return {};
  const ghKey = getConnectionKey('github');
  if (!ghKey) return {};
  return { Authorization: `token ${ghKey}`, Accept: 'application/vnd.github+json' };
}

// Text of the last few documents that are costly to produce again (a PDF has
// to be downloaded and parsed), so reading on with `offset` is immediate.
const TEXT_CACHE_MS = 5 * 60 * 1000;
const TEXT_CACHE_MAX = 4;
const _textCache = new Map();

function rememberText(url, doc) {
  _textCache.delete(url);
  _textCache.set(url, { ...doc, at: Date.now() });
  while (_textCache.size > TEXT_CACHE_MAX) _textCache.delete(_textCache.keys().next().value);
}

function recallText(url) {
  const hit = _textCache.get(url);
  if (!hit) return null;
  if (Date.now() - hit.at > TEXT_CACHE_MS) { _textCache.delete(url); return null; }
  return hit;
}

/**
 * The text web_fetch returns for a document: a one-line description, any
 * notes, the content (one part of it when it is long) marked as coming from
 * the web, and how to read on.
 */
function present({ head, source, notes = [], text }, offset = 0) {
  const body = String(text || '');
  if (offset > 0 && offset >= body.length) {
    return `Error: offset ${offset} is past the end of this content (${body.length.toLocaleString('en-US')} characters in total).`;
  }
  const part = reader.paginate(body, offset);
  let out = head;
  for (const note of notes) out += `\nNote: ${note}`;
  out += '\n\n' + reader.wrapUntrusted(source, part.text || '(no text)');
  const where = reader.partNote(part);
  if (where) out += '\n\n' + where;
  return out;
}

/** Save downloaded image bytes under artifacts/downloads and say where. */
function saveImage(url, bytes, contentType) {
  const downloadsDir = path.join(ARTIFACTS_DIR, 'downloads');
  if (!fs.existsSync(downloadsDir)) fs.mkdirSync(downloadsDir, { recursive: true });
  const fromUrl = (url.match(/\.(png|jpg|jpeg|gif|webp|svg|bmp|ico)(\?|$)/i) || [])[1];
  const ext = (fromUrl || IMAGE_TYPE_EXT[String(contentType || '').split(';')[0].trim().toLowerCase()] || 'png').toLowerCase();
  const fname = `web-${Date.now()}.${ext}`;
  const outPath = path.join(downloadsDir, fname);
  const size = bytes.length;
  if (size < 100) return `Error: downloaded file too small (${size} bytes), likely not a valid image`;
  fs.writeFileSync(outPath, bytes);
  const sizeFmt = size < 1024 ? `${size}B` : `${(size / 1024).toFixed(0)}KB`;
  return `Image downloaded and saved locally.\nPath: /artifacts/downloads/${fname}\nSize: ${sizeFmt}\nUse this path in HTML artifacts: <img src="/artifacts/downloads/${fname}">`;
}

/** Put stealth-siphon's remarks about how a page was read into plain words. */
function readerNotes(warnings = []) {
  return warnings.map((w) => {
    let m;
    if (/JavaScript-rendered; used headless browser/.test(w)) return 'this page is built by JavaScript, so it was rendered in a headless browser.';
    if ((m = w.match(/HTTP fetch returned (\d+); retried with headless browser/))) return `the site refused a plain request (HTTP ${m[1]}), so the page was loaded in a headless browser.`;
    if (/no Chrome is available/.test(w)) return 'this page seems to need JavaScript, and no Chrome, Chromium or Edge was found to render it. The text below is what the server sent and may be incomplete.';
    if ((m = w.match(/Browser fallback failed \((.*)\); returning plain HTTP result/))) return `rendering in a headless browser failed (${m[1]}). The text below is what the server sent and may be incomplete.`;
    return w;
  });
}

/**
 * Get the response for a URL in one shape, whichever fetcher is in use:
 * { status, finalUrl, contentType, bytes: Buffer|null, text: string|null, notes, raw? }
 * `text` is null for a file (PDF, image, archive); `bytes` is null when only text is held.
 */
async function getResponse(url, headers, { render = 'auto' } = {}) {
  if (reader.engine()) {
    const raw = await reader.fetchRaw(url, {
      headers,
      render,
      // Requests made with the user's own GitHub token are the user's access, not a crawl.
      skipRobots: !!headers.Authorization,
    });
    return {
      status: raw.status,
      finalUrl: raw.finalUrl || url,
      contentType: String(raw.contentType || '').toLowerCase(),
      bytes: raw.buffer || null,
      text: raw.body,
      notes: readerNotes(raw.warnings),
      raw,
    };
  }
  const { data, headers: responseHeaders, statusCode, finalUrl } = await httpGet(url, headers);
  const contentType = String(responseHeaders?.['content-type'] || '').toLowerCase();
  const isFile = _looksLikePdf(data, responseHeaders) || /^(image|audio|video)\//.test(contentType);
  return {
    status: statusCode,
    finalUrl: finalUrl || url,
    contentType,
    bytes: data,
    text: isFile ? null : data.toString('utf-8'),
    notes: [],
  };
}

async function webFetch(args) {
  const url = args.url;
  if (!url) return 'Error: no url provided';

  if (!url.startsWith('http://') && !url.startsWith('https://')) {
    return 'Error: URL must start with http:// or https://';
  }
  const offset = Math.max(0, Math.floor(Number(args.offset)) || 0);

  try {
    // Reading on in a document fetched a moment ago (PDFs, transcripts)
    if (offset > 0) {
      const earlier = recallText(url);
      if (earlier) return present(earlier, offset);
    }
    const loaded = await loadDocument(url, args);
    if (loaded.reply !== undefined) return loaded.reply;
    return present(loaded.doc, offset);
  } catch (err) {
    return reader.explain(err, url);
  }
}

/**
 * Fetch a URL and turn it into text.
 * Returns { doc: { head, source, notes, text, title, kind } } for something
 * readable, or { reply } — the sentence web_fetch answers with when there is
 * no text to page through (an error, a saved image, a file).
 * `noImages` (used by Deep Research) refuses an image instead of saving it.
 */
async function loadDocument(url, args = {}) {
  {
    const headers = githubHeaders(url);
    const wantsImage = !args.noImages && (isImageUrl(url) || !!args.save_image);
    const res = await getResponse(url, headers, {
      render: wantsImage ? 'never' : args.render ? 'always' : 'auto',
    });
    const notes = res.notes;

    if (res.status >= 400) {
      let out = `Error: failed to fetch ${url}: the server answered HTTP ${res.status}.`;
      if ([401, 403, 429, 503].includes(res.status)) out += ' The site may require a login or refuse automated access.';
      let said = '';
      if (res.text) {
        try {
          said = res.raw ? reader.toPage(res.raw, { full: true }).content : htmlToText(res.text);
        } catch { said = ''; }
      }
      if (said && said.trim()) out += '\n\n' + reader.wrapUntrusted(res.finalUrl, said.trim().slice(0, 1500));
      return { reply: out, status: res.status };
    }

    // Images: saved locally, and the local path returned for use in artifacts
    if (wantsImage || res.contentType.startsWith('image/')) {
      if (args.noImages) return { reply: `Error: ${url} is an image, not a page to read.` };
      const bytes = res.bytes || Buffer.from(res.text || '', 'utf-8');
      return { reply: saveImage(url, bytes, res.contentType) };
    }

    // PDFs: detected by Content-Type or by their first bytes, since servers
    // mislabel them (text/html for a static .pdf is surprisingly common).
    if (res.bytes && _looksLikePdf(res.bytes, { 'content-type': res.contentType })) {
      try {
        const { text, pages, title, author } = await _extractPdfText(res.bytes);
        if (!text) {
          return { reply: `Fetched PDF from ${url} (${res.bytes.length} bytes, ${pages || '?'} pages) but it appears to contain no extractable text (scanned/image-only). Consider using web_search for the document's contents instead.` };
        }
        let head = `[PDF] ${title || url}`;
        if (author) head += ` — ${author}`;
        if (pages) head += ` (${pages} page${pages === 1 ? '' : 's'})`;
        const doc = { head, source: res.finalUrl, notes, text, title: title || '', kind: 'PDF' };
        rememberText(url, doc);
        return { doc };
      } catch (pdfErr) {
        console.warn(`[web_fetch] PDF extraction failed for ${url}: ${pdfErr.message}`);
        return { reply: `Error: detected PDF at ${url} but extraction failed: ${pdfErr.message}. The document may be encrypted, scanned, or malformed.` };
      }
    }

    // Any other file: there is no text to give back
    if (res.text === null) {
      const size = res.bytes ? `${res.bytes.length.toLocaleString('en-US')} bytes` : 'unknown size';
      return { reply: `Error: ${url} is a file web_fetch cannot read as text (${res.contentType || 'unknown type'}, ${size}).` };
    }

    const text = res.text.trim();
    if (!text) return { reply: `Error: no content fetched from ${url}` };

    // WebVTT auto-extract. Detection covers both Content-Type (text/vtt) and
    // the WEBVTT signature on the first line, since hosted transcripts often
    // come back as application/octet-stream or text/plain.
    if (res.contentType.includes('text/vtt') || /\.vtt(\?|$)/i.test(url) || looksLikeVtt(text)) {
      const vtt = parseVtt(text);
      if (vtt.text) {
        let head = `[VTT transcript] ${url}`;
        if (vtt.speakers.length) head += ` — speakers: ${vtt.speakers.join(', ')}`;
        head += ` (${vtt.cueCount} cue${vtt.cueCount === 1 ? '' : 's'})`;
        const doc = { head, source: res.finalUrl, notes, text: vtt.text, title: '', kind: 'VTT transcript' };
        rememberText(url, doc);
        return { doc };
      }
      // empty parse — fall through so the caller still sees something
    }

    // Web pages, JSON and plain text
    const looksHtml = /html|xml/.test(res.contentType) || (!res.contentType && /<html[\s>]/i.test(text));
    if (res.raw) {
      const page = reader.toPage(res.raw, { full: !!args.full, selector: args.selector || undefined });
      const pageNotes = [...notes, ...readerNotes(page.warnings).filter(n => !notes.includes(n))];
      if (args.render && res.raw.mode === 'browser' && !pageNotes.some(n => /headless browser/.test(n))) {
        pageNotes.push('rendered in a headless browser, as asked.');
      }
      const content = (page.content || '').trim();
      if (!content) {
        pageNotes.push(args.full || args.selector
          ? 'no readable text was found on this page.'
          : 'no readable text was found in the main part of this page; try again with full: true.');
      }
      const kind = looksHtml ? 'Web page' : /json/.test(res.contentType) ? 'JSON' : 'Text';
      const head = `[${kind}] ${page.title ? `${page.title} — ` : ''}${res.finalUrl}`;
      return { doc: { head, source: res.finalUrl, notes: pageNotes, text: content, title: page.title || '', kind } };
    }

    // Built-in path (stealth-siphon not installed): tags stripped, no rendering
    const plain = looksHtml ? (htmlToText(text) || text.slice(0, 50000)) : text;
    const kind = looksHtml ? 'Web page' : /json/.test(res.contentType) ? 'JSON' : 'Text';
    const titleMatch = looksHtml ? text.match(/<title[^>]*>([\s\S]*?)<\/title>/i) : null;
    const title = titleMatch ? htmlToText(titleMatch[1]).replace(/\s+/g, ' ').trim().slice(0, 200) : '';
    return { doc: { head: `[${kind}] ${res.finalUrl}`, source: res.finalUrl, notes, text: plain, title, kind } };
  }
}

/**
 * Read one page for code that wants the pieces and not web_fetch's reply text
 * (Deep Research). Never throws.
 * @returns {Promise<{ok: true, url: string, title: string, kind: string, text: string, notes: string[]}
 *   | {ok: false, url: string, error: string}>}
 */
async function readPage(url, { full } = {}) {
  const plainError = (msg) => String(msg).replace(/^Error:\s*/, '').split('\n')[0];
  if (!/^https?:\/\//i.test(String(url || ''))) return { ok: false, url, error: 'not a web address' };
  try {
    const loaded = await loadDocument(url, { noImages: true, full });
    if (loaded.reply !== undefined) return { ok: false, url, error: plainError(loaded.reply) };
    const doc = loaded.doc;
    return {
      ok: true,
      url: doc.source || url,
      title: doc.title || '',
      kind: doc.kind || 'Web page',
      text: String(doc.text || ''),
      notes: doc.notes || [],
    };
  } catch (err) {
    return { ok: false, url, error: plainError(reader.explain(err, url)) };
  }
}

async function webSearch(args) {
  const query = args.query;
  if (!query) return 'Error: no query provided';

  const found = await searchResults(query, args.count);
  if (found.raw !== undefined) return found.raw;
  if (found.error) return `Error: search failed: ${found.error}`;
  if (found.results.length === 0) return `No search results found for: ${query}`;

  let output = `Search results for: ${query}\n\n`;
  for (let i = 0; i < found.results.length; i++) {
    const r = found.results[i];
    output += `${i + 1}. ${r.title || '(no title)'}\n`;
    output += `   ${r.url || ''}\n`;
    // Brave always printed its description line, DuckDuckGo only a snippet it had
    if (r.snippet || found.provider === 'brave') output += `   ${r.snippet || ''}\n`;
    output += '\n';
  }
  return output;
}

/**
 * Search the web and give the results as data.
 * @returns {Promise<{provider: 'brave'|'duckduckgo', results: {title, url, snippet}[], error?: string, blocked?: boolean, raw?: string}>}
 *   `error` is set when the search itself failed (as opposed to finding nothing);
 *   `blocked` when the search engine answered with a bot check, which lifts with time.
 *   Titles and snippets are as the search engine sent them (Brave marks matched words with tags).
 */
async function searchResults(query, count) {
  const apiKey = getConnectionKey('brave_search');
  const n = Math.min(Math.max(Number(count) || 5, 1), 20);

  // Prefer the Brave API when configured, but fall back to DuckDuckGo if Brave
  // fails (bad/expired key, rate limit, HTTP 422, network error) so search keeps
  // working instead of dead-ending on a provider error.
  if (apiKey) {
    const brave = await braveSearch(query, n, apiKey);
    if (brave !== null) return { provider: 'brave', ...brave };
    console.warn('[web_search] Brave API unavailable — falling back to DuckDuckGo');
  }
  return { provider: 'duckduckgo', ...(await duckDuckGoSearch(query, n)) };
}

// Returns { results } on success ({ results: [], raw } when the answer is not
// the JSON expected), or null to signal the caller that Brave is unavailable
// and it should fall back to another provider.
async function braveSearch(query, count, apiKey) {
  const encoded = encodeURIComponent(query);
  try {
    const url = `https://api.search.brave.com/res/v1/web/search?q=${encoded}&count=${count}`;
    const { data, statusCode } = await httpGet(url, {
      'Accept': 'application/json',
      'X-Subscription-Token': apiKey,
    });

    if (statusCode !== 200) {
      console.warn(`[web_search] Brave API returned HTTP ${statusCode}`);
      return null; // let webSearch fall back to DuckDuckGo
    }

    try {
      const json = JSON.parse(data.toString('utf-8'));
      const results = (json.web?.results || []).slice(0, count).map(r => ({
        title: r.title || '',
        url: r.url || '',
        snippet: r.description || '',
      }));
      return { results };
    } catch {
      return { results: [], raw: data.toString('utf-8').slice(0, 8000) };
    }
  } catch (err) {
    console.warn(`[web_search] Brave API request failed: ${err.message}`);
    return null; // let webSearch fall back to DuckDuckGo
  }
}

// ── Search result pages ─────────────────────────────────────────────────────

const SEARCH_HEADERS = {
  'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
};

// Searches go out one at a time with a pause between them: a burst is what a
// search engine takes for a bot. PRE_SEARCH_GAP_MS changes the pause (tests: 0).
let _searchQueue = Promise.resolve();
let _lastSearchAt = 0;
function searchGapMs() {
  const n = Number(process.env.PRE_SEARCH_GAP_MS);
  return process.env.PRE_SEARCH_GAP_MS !== undefined && Number.isFinite(n) && n >= 0 ? n : 1200;
}
function searchInTurn(fn) {
  const run = _searchQueue.then(async () => {
    const wait = _lastSearchAt + searchGapMs() - Date.now();
    if (wait > 0) await new Promise(resolve => setTimeout(resolve, wait));
    try { return await fn(); } finally { _lastSearchAt = Date.now(); }
  });
  _searchQueue = run.catch(() => {});
  return run;
}

/**
 * Get a search results page: { status, html, via }.
 *
 * Through stealth-siphon's headless browser when there is one. A search engine
 * answers a real browser; a script's request gets a "prove you are human" page
 * after the second search or so (measured against DuckDuckGo: blocked on the
 * third plain request, ten of ten through the browser). Without a browser the
 * library's plain request is used, and without the library the built-in one.
 * robots.txt is not consulted here: a search is the user asking a search
 * engine, as it was before this went through the library.
 */
async function fetchSearchPage(url) {
  if (reader.engine()) {
    if (reader.canRender()) {
      try {
        const raw = await reader.fetchRaw(url, { render: 'always', skipRobots: true });
        return { status: raw.status, html: String(raw.body || ''), via: 'browser' };
      } catch (err) {
        console.warn(`[web_search] the browser could not run the search (${String(err && err.message).split('\n')[0]}) — using a plain request`);
      }
    }
    const raw = await reader.fetchRaw(url, { render: 'never', skipRobots: true });
    return { status: raw.status, html: String(raw.body || ''), via: 'http' };
  }
  const { data, statusCode } = await httpGet(url, SEARCH_HEADERS);
  return { status: statusCode, html: data.toString('utf-8'), via: 'builtin' };
}

const DDG_BLOCKED = 'DuckDuckGo answered with a "prove you are human" page instead of results: too many automated searches from this network address. '
  + 'It usually lifts within the hour. A Brave Search API key (Settings, Connections) avoids it.';

async function duckDuckGoSearch(query, count) {
  const encoded = encodeURIComponent(query);
  try {
    const url = `https://html.duckduckgo.com/html/?q=${encoded}`;
    const { status, html } = await searchInTurn(() => fetchSearchPage(url));
    // The bot check comes as HTTP 202 with a puzzle in place of the results
    const challenged = [202, 403, 429].includes(status) || /anomaly-modal|challenge-form|bots use DuckDuckGo/i.test(html);

    // Parse results from DuckDuckGo HTML response
    const results = [];
    // Each result is in a <div class="result ..."> block
    const resultBlocks = html.match(/<a class="result__a"[^>]*>[\s\S]*?<\/a>[\s\S]*?<a class="result__snippet"[^>]*>[\s\S]*?<\/a>/g)
      || html.match(/<a class="result__a"[^>]*>[\s\S]*?<\/a>[\s\S]*?<td class="result__snippet">[\s\S]*?<\/td>/g)
      || [];

    for (const block of resultBlocks) {
      if (results.length >= count) break;
      const linkMatch = block.match(/<a class="result__a"[^>]*href="([^"]*)"[^>]*>([\s\S]*?)<\/a>/);
      const snippetMatch = block.match(/class="result__snippet"[^>]*>([\s\S]*?)<\/(?:a|td)>/);

      if (linkMatch) {
        let resultUrl = linkMatch[1];
        const uddgMatch = resultUrl.match(/uddg=([^&]+)/);
        if (uddgMatch) resultUrl = decodeURIComponent(uddgMatch[1]);

        const title = linkMatch[2].replace(/<[^>]+>/g, '').trim();
        const snippet = snippetMatch
          ? snippetMatch[1].replace(/<[^>]+>/g, '').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#x27;/g, "'").trim()
          : '';

        if (resultUrl && title) {
          results.push({ title, url: resultUrl, snippet });
        }
      }
    }

    if (results.length === 0) {
      // Fallback: try simpler regex for older DDG format
      const simpleLinks = html.match(/<a[^>]*class="result__url"[^>]*href="([^"]*)"[^>]*>([\s\S]*?)<\/a>/g) || [];
      for (const link of simpleLinks) {
        if (results.length >= count) break;
        const m = link.match(/href="([^"]*)"[^>]*>([\s\S]*?)<\/a>/);
        if (m) {
          let resultUrl = m[1];
          const uddgMatch = resultUrl.match(/uddg=([^&]+)/);
          if (uddgMatch) resultUrl = decodeURIComponent(uddgMatch[1]);
          results.push({ title: m[2].replace(/<[^>]+>/g, '').trim(), url: resultUrl, snippet: '' });
        }
      }
    }

    if (results.length === 0 && challenged) return { results: [], blocked: true, error: DDG_BLOCKED };
    return { results };
  } catch (err) {
    return { results: [], error: err.message };
  }
}

module.exports = { webFetch, webSearch, searchResults, readPage, githubHeaders, _httpGet: httpGet };
