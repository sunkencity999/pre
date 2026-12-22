// PRE Web GUI — bearer-token authentication.
//
// Defends the agent (which runs bash and holds cloud credentials) against other
// local processes/users on the machine. The loopback bind + WS origin allowlist
// (see server.js) already stop LAN peers and malicious websites; this adds a
// per-install secret on top.
//
// OFF by default — enable with PRE_REQUIRE_AUTH=1. When off, every export here
// is a pass-through, so behavior is identical to no-auth.
//
// Token delivery:
//   - Browser SPA receives the token via the URL fragment (#token=...) injected
//     by the launchers, caches it in sessionStorage, and sends it as
//     `Authorization: Bearer` on fetch and `?token=` on the WebSocket.
//   - Local non-browser clients read ~/.pre/auth-token directly (0600).
//   - Health endpoints (/api/status, /api/version, /v1/models) stay open so
//     readiness probes (mcp-stdio, launchers) work without the token.

const fs = require('fs');
const crypto = require('crypto');
const { AUTH_TOKEN_FILE } = require('./constants');

// Endpoints that must remain reachable without a token (readiness/health only —
// nothing that can drive the agent or read user data).
const OPEN_PATH_PREFIXES = ['/api/status', '/api/version', '/v1/models'];

let cachedToken = null;

function isAuthRequired() {
  return process.env.PRE_REQUIRE_AUTH === '1';
}

/**
 * Return the install token, generating + persisting it (0600) on first call.
 * Always callable; generating the token even when auth is off means enabling
 * PRE_REQUIRE_AUTH later needs no separate setup step.
 */
function getOrCreateToken() {
  if (cachedToken) return cachedToken;
  try {
    if (fs.existsSync(AUTH_TOKEN_FILE)) {
      const existing = fs.readFileSync(AUTH_TOKEN_FILE, 'utf-8').trim();
      if (existing) {
        cachedToken = existing;
        return cachedToken;
      }
    }
  } catch (_e) {}

  const token = crypto.randomBytes(32).toString('hex');
  try {
    fs.writeFileSync(AUTH_TOKEN_FILE, token, { mode: 0o600 });
    // Tighten in case the file pre-existed with looser perms.
    try { fs.chmodSync(AUTH_TOKEN_FILE, 0o600); } catch (_e) {}
  } catch (err) {
    console.warn(`[auth] could not persist auth token: ${err.message}`);
  }
  cachedToken = token;
  return cachedToken;
}

/** Extract a presented token from an HTTP request (header or query). */
function extractTokenFromReq(req) {
  const auth = req.headers?.['authorization'] || req.headers?.['Authorization'];
  if (auth && /^Bearer\s+/i.test(auth)) return auth.replace(/^Bearer\s+/i, '').trim();
  const headerTok = req.headers?.['x-pre-token'];
  if (headerTok) return String(headerTok).trim();
  // Query param (used by the browser WebSocket, which can't set headers).
  try {
    const url = new URL(req.url, 'http://localhost');
    const q = url.searchParams.get('token');
    if (q) return q.trim();
  } catch (_e) {}
  return null;
}

/** Constant-time token comparison. */
function tokenMatches(presented) {
  if (!presented) return false;
  const expected = getOrCreateToken();
  const a = Buffer.from(String(presented));
  const b = Buffer.from(expected);
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function isOpenPath(pathname) {
  return OPEN_PATH_PREFIXES.some(p => pathname === p || pathname.startsWith(p + '/'));
}

/**
 * Express middleware for /api and /mcp. Pass-through when auth is disabled.
 * Health/readiness paths are always allowed.
 */
function restAuthMiddleware(req, res, next) {
  if (!isAuthRequired()) return next();
  // req.path is relative to the mount point; req.originalUrl has the full path.
  const pathname = (req.originalUrl || req.url || '').split('?')[0];
  if (isOpenPath(pathname)) return next();
  if (tokenMatches(extractTokenFromReq(req))) return next();
  res.status(401).json({ error: 'Unauthorized', detail: 'Missing or invalid PRE auth token.' });
}

/**
 * Decide whether a WebSocket upgrade is allowed.
 * - Auth off: allowed (origin check is handled separately in server.js).
 * - Auth on + browser client (Origin present): require a valid token.
 * - Auth on + no Origin (trusted local non-browser client: buddy bridge, CLI):
 *   allowed without a token — these read ~/.pre/auth-token only if they choose
 *   to, and the loopback bind already restricts who can reach the socket.
 */
function isWsAuthOk({ origin, req }) {
  if (!isAuthRequired()) return true;
  if (!origin) return true; // local non-browser client
  return tokenMatches(extractTokenFromReq(req));
}

module.exports = {
  isAuthRequired,
  getOrCreateToken,
  extractTokenFromReq,
  tokenMatches,
  restAuthMiddleware,
  isWsAuthOk,
  OPEN_PATH_PREFIXES,
  _resetCacheForTests: () => { cachedToken = null; },
};
