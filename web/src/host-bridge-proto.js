// PRE — host bridge: what both ends share
//
// The host bridge lets a PRE server that has no screen of its own (one that
// runs in a container, such as a holon deck) see and operate the desktop of
// the computer it runs on. A small helper runs on that computer, in the
// user's own session, and connects *out* to the server — nothing listens on
// the user's computer, and it works the same under Docker Desktop and a plain
// Linux engine, because the server's port is already published to the host.
//
//   helper                                   server
//   POST /host-bridge/connect {nonce}   →    {nonce, proof}        server proves it holds the token
//   POST /host-bridge/attach  {proof, hello} →  a stream of JSON lines (requests for the helper)
//   POST /host-bridge/event   (signed)  →    results, confirmation questions
//
// Both ends hold one shared secret (the token). Neither sends it: each proves
// it with an HMAC over the other's random number. That matters in both
// directions — a program that took the server's port must not get to drive
// the desktop, and a program that reached the server must not get to pose as
// the desktop. Events are signed with a per-connection key and numbered, so
// they cannot be forged or replayed.
//
// Node built-ins only: the helper runs from a bare checkout.

const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');

const PROTOCOL = 1;
const TAG = `pre-host-bridge/${PROTOCOL}`;
const MIN_TOKEN = 32;
const MAX_EVENT_BYTES = 48 * 1024 * 1024; // a result can carry a screenshot
const HEARTBEAT_MS = 15000;

function hmac(key, text) {
  return crypto.createHmac('sha256', String(key)).update(String(text)).digest('hex');
}
function sha256(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}
/** Compare two hex strings without leaking where they differ. */
function same(a, b) {
  const x = Buffer.from(String(a || ''));
  const y = Buffer.from(String(b || ''));
  return x.length === y.length && x.length > 0 && crypto.timingSafeEqual(x, y);
}
function nonce() {
  return crypto.randomBytes(16).toString('hex');
}
function newToken() {
  return crypto.randomBytes(32).toString('hex');
}
function validToken(token) {
  return typeof token === 'string' && token.length >= MIN_TOKEN && !/\s/.test(token);
}

const serverProof = (token, hostNonce, serverNonce) => hmac(token, `${TAG} server ${hostNonce} ${serverNonce}`);
const hostProof = (token, serverNonce, hostNonce) => hmac(token, `${TAG} host ${serverNonce} ${hostNonce}`);
const sessionKey = (token, serverNonce, hostNonce) => hmac(token, `${TAG} session ${serverNonce} ${hostNonce}`);
/** Signature of one event: its number and its exact bytes. */
const signEvent = (key, seq, body) => hmac(key, `${TAG} event ${seq} ${sha256(body)}`);

// ── Where the token and the helper's settings live ─────────────────────────

function preDir() {
  return path.join(os.homedir(), '.pre');
}
/** The server's copy of the token: PRE_HOST_BRIDGE_TOKEN, else this file. */
function serverTokenFile() {
  return process.env.PRE_HOST_BRIDGE_TOKEN_FILE || path.join(preDir(), 'host-bridge-token');
}
/** The helper's settings: { url, token | tokenFile, tools? }. */
function helperConfigFile() {
  return process.env.PRE_HOST_BRIDGE_CONFIG || path.join(preDir(), 'host-bridge.json');
}

function readTokenFile(file) {
  try { return fs.readFileSync(file, 'utf-8').trim(); } catch { return ''; }
}

/** Write a secret so only its owner can read it. */
function writePrivate(file, text) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, text, { mode: 0o600 });
  try { fs.chmodSync(tmp, 0o600); } catch { /* Windows: the user's profile folder is private already */ }
  fs.renameSync(tmp, file);
}

/** Only this computer may be reached over plain http. */
function isLoopbackHost(hostname) {
  const h = String(hostname || '').toLowerCase().replace(/^\[|\]$/g, '');
  return h === 'localhost' || h === '::1' || /^127\.\d+\.\d+\.\d+$/.test(h);
}

module.exports = {
  PROTOCOL, MIN_TOKEN, MAX_EVENT_BYTES, HEARTBEAT_MS,
  hmac, sha256, same, nonce, newToken, validToken,
  serverProof, hostProof, sessionKey, signEvent,
  preDir, serverTokenFile, helperConfigFile, readTokenFile, writePrivate, isLoopbackHost,
};
