// PRE Web GUI — Delegate to frontier AI models
// Sends prompts to Claude Code, Codex, or Gemini CLI tools
// and captures the response for display in the GUI.
//
// The prompt always goes to the CLI on its standard input, never on its
// command line: a research prompt runs to hundreds of kilobytes (Windows allows
// 32K per command line, Linux 128K per argument), a command line is visible in
// the process list, and on Windows the CLIs are .cmd launchers that have to be
// started through cmd.exe, where text from a user or a web page must not end
// up being parsed as a command.

const { execSync, spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { whichCmd } = require('../platform');

const IS_WIN = process.platform === 'win32';

// CLI configurations for each delegate. buildArgs() returns the arguments for a
// one-shot, non-interactive run that reads the prompt from standard input.
const DELEGATES = {
  claude: {
    name: 'Claude',
    description: 'Anthropic Claude (Opus/Sonnet) via Claude Code CLI',
    command: 'claude',
    // -p = print mode (prompt from stdin), plain text out, --tools "" = no tool use
    buildArgs: () => ['-p', '--output-format', 'text', '--tools', ''],
    icon: 'C',
    color: '#cc785c',
  },
  codex: {
    name: 'Codex',
    description: 'OpenAI Codex CLI',
    command: 'codex',
    // `codex exec` is the non-interactive mode ("-" = prompt from stdin). It may
    // look at files but not change them, keeps no session file, and writes its
    // final answer to outFile; what it prints on the way is progress, not answer.
    buildArgs: ({ outFile } = {}) => [
      'exec', '--skip-git-repo-check', '--sandbox', 'read-only', '--ephemeral', '--color', 'never',
      ...(outFile ? ['-o', outFile] : []), '-',
    ],
    usesOutFile: true,
    bufferOutput: true,
    icon: 'X',
    color: '#10a37f',
  },
  gemini: {
    name: 'Gemini',
    description: 'Google Gemini CLI',
    command: 'gemini',
    // Piped input is the prompt (non-interactive mode); text output for clean output
    buildArgs: () => ['-o', 'text'],
    // Gemini may prefix MCP server status messages (sometimes without newlines);
    // buffer and strip them
    bufferOutput: true,
    cleanOutput: (raw) => {
      // Strip MCP auth messages that may be concatenated without newlines
      let cleaned = raw;
      // Remove "MCP server 'name' requires authentication using: /mcp auth name" patterns
      // The server name after "/mcp auth" is always a single word matching the quoted name
      cleaned = cleaned.replace(/MCP server '([^']*)' requires authentication using: \/mcp auth \1/gi, '');
      // Remove any remaining MCP status lines
      cleaned = cleaned.split('\n').filter(line => {
        const t = line.trim();
        return !(t.startsWith('MCP server') || t.includes('/mcp auth'));
      }).join('\n');
      return cleaned.trim();
    },
    icon: 'G',
    color: '#4285f4',
  },
};

// ── Which CLIs are installed ────────────────────────────────────────────────

// Looking a CLI up and asking its version starts a process each (Claude Code
// takes about a second), and the answer is asked for on every page load.
const AVAILABILITY_TTL_MS = 60 * 1000;
let _availability = null;
let _availabilityAt = 0;

function versionOf(command) {
  try {
    // Through the shell, so that a .cmd launcher works on Windows
    return execSync(`${command} --version`, {
      encoding: 'utf-8', timeout: 8000, stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true, env: process.env,
    }).trim().split('\n')[0].trim();
  } catch {
    return '';
  }
}

/**
 * Check which AI CLIs are installed. A CLI that is not on the PATH is not
 * available: the UI offers only the ones that are.
 * @param {Object} [opts]
 * @param {boolean} [opts.refresh] - look again now instead of using the last answer
 * @returns {Object} { claude: { available, version, path }, ... }
 */
function checkAvailability({ refresh = false } = {}) {
  if (!refresh && _availability && Date.now() - _availabilityAt < AVAILABILITY_TTL_MS) return _availability;
  const result = {};
  for (const [key, config] of Object.entries(DELEGATES)) {
    const about = { name: config.name, description: config.description, icon: config.icon, color: config.color };
    const cmdPath = whichCmd(config.command);
    result[key] = cmdPath
      ? { available: true, path: cmdPath, version: versionOf(config.command), ...about }
      : { available: false, ...about, installHint: getInstallHint(key) };
  }
  _availability = result;
  _availabilityAt = Date.now();
  return result;
}

/** The delegates that can be used right now, e.g. ['claude', 'codex']. */
function availableDelegates(opts) {
  const all = checkAvailability(opts);
  return Object.keys(all).filter(k => all[k].available);
}

function getInstallHint(key) {
  switch (key) {
    case 'claude': return 'npm install -g @anthropic-ai/claude-code';
    case 'codex': return 'npm install -g @openai/codex';
    case 'gemini': return 'npm install -g @google/gemini-cli';
    default: return '';
  }
}

// ── Running one ─────────────────────────────────────────────────────────────

/**
 * Where a delegate runs: a folder of PRE's own, so that the CLI does not pick
 * up project instructions or files from wherever the PRE server was started.
 */
function workDir() {
  const dir = path.join(os.homedir(), '.pre', 'delegate');
  try { fs.mkdirSync(dir, { recursive: true }); } catch { return os.tmpdir(); }
  return dir;
}

/** One argument for a cmd.exe command line. The arguments here are fixed words and file names. */
function winQuote(arg) {
  const a = String(arg);
  if (a === '') return '""';
  return /[\s"&|<>^()%!,;=]/.test(a) ? `"${a.replace(/"/g, '""')}"` : a;
}

function startCli(config, args, cwd) {
  const opts = {
    cwd,
    env: { ...process.env, NO_COLOR: '1', TERM: 'dumb' },
    stdio: ['pipe', 'pipe', 'pipe'],
    windowsHide: true,
  };
  // Windows: the CLIs are installed as .cmd launchers (npm) or .exe files; cmd.exe finds either
  if (IS_WIN) return spawn([config.command, ...args.map(winQuote)].join(' '), [], { ...opts, shell: true });
  return spawn(config.command, args, opts);
}

/** Stop the CLI and what it started (on Windows the CLI is a child of cmd.exe). */
function stopCli(child) {
  if (!child || child.exitCode !== null) return;
  if (IS_WIN && child.pid) {
    try {
      spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true }).on('error', () => {});
      return;
    } catch { /* fall through */ }
  }
  try { child.kill('SIGTERM'); } catch { /* already gone */ }
}

/**
 * Execute a prompt via a delegate AI CLI
 * @param {string} target - 'claude', 'codex', or 'gemini'
 * @param {string} prompt - The prompt to send
 * @param {Object} opts
 * @param {Function} opts.onToken - Called with partial output chunks
 * @param {AbortSignal} opts.signal - For cancellation
 * @param {number} opts.timeout - Timeout in ms (default: 5 minutes)
 * @returns {Promise<{response: string, duration: number, partial?: boolean}>}
 */
function execute(target, prompt, { onToken, signal, timeout = 300000 } = {}) {
  return new Promise((resolve, reject) => {
    const config = DELEGATES[target];
    if (!config) return reject(new Error(`Unknown delegate: ${target}`));

    // Verify CLI is available
    if (!whichCmd(config.command)) {
      return reject(new Error(`${config.name} CLI not installed. Install with: ${getInstallHint(target)}`));
    }
    if (signal && signal.aborted) return reject(new Error('Cancelled'));

    const cwd = workDir();
    // A plain file name inside cwd: nothing that needs quoting on any platform
    const outName = config.usesOutFile
      ? `answer-${process.pid}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}.txt`
      : '';
    const outFile = outName ? path.join(cwd, outName) : '';
    const args = config.buildArgs({ outFile: outName });

    const startTime = Date.now();
    let output = '';
    let stderr = '';
    let timedOut = false;
    let settled = false;
    let timer = null;
    let onAbort = null;

    const finish = (fn, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (signal && onAbort) signal.removeEventListener('abort', onAbort);
      if (outFile) { try { fs.unlinkSync(outFile); } catch { /* never written */ } }
      fn(value);
    };

    let child;
    try {
      child = startCli(config, args, cwd);
    } catch (err) {
      return finish(reject, new Error(`Failed to start ${config.name}: ${err.message}`));
    }

    if (signal) {
      onAbort = () => {
        stopCli(child);
        finish(reject, new Error('Cancelled'));
      };
      signal.addEventListener('abort', onAbort, { once: true });
    }

    timer = setTimeout(() => {
      timedOut = true;
      stopCli(child);
    }, timeout);

    child.stdout.on('data', (chunk) => {
      const text = chunk.toString();
      output += text;
      if (onToken && !config.bufferOutput && !settled) onToken(text);
    });

    // Capture stderr but don't fail on it (CLIs often print progress to stderr)
    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
    });

    // The answer: what the CLI wrote to its answer file if it has one, else what it printed
    const answer = () => {
      let text = '';
      if (outFile) {
        try { text = fs.readFileSync(outFile, 'utf-8'); } catch { text = ''; }
      }
      if (!text.trim()) text = output;
      let cleaned = stripAnsi(text).trim();
      if (config.cleanOutput) cleaned = config.cleanOutput(cleaned);
      return cleaned;
    };

    child.on('close', (code) => {
      const duration = Date.now() - startTime;

      if (timedOut) {
        // If we have partial output, don't reject — return what we have
        const cleaned = answer();
        if (cleaned.length > 1000) {
          console.log(`[delegate] ${config.name} timed out after ${Math.round(timeout / 1000)}s but has ${cleaned.length} chars of partial output`);
          return finish(resolve, { response: cleaned, duration, partial: true });
        }
        return finish(reject, new Error(`${config.name} timed out after ${Math.round(timeout / 1000)}s`));
      }

      const cleaned = answer();

      if (code !== 0 && !cleaned) {
        // Extract a human-readable error from stderr (skip minified JS stack traces)
        const errMsg = extractErrorMessage(stderr) ||
          `exited with code ${code}`;
        return finish(reject, new Error(`${config.name}: ${errMsg}`));
      }
      if (!cleaned) {
        const errMsg = extractErrorMessage(stderr);
        return finish(reject, new Error(`${config.name} gave no answer${errMsg ? `: ${errMsg}` : ''}`));
      }

      // For buffered delegates, send the cleaned output as a single token
      if (config.bufferOutput && onToken) {
        onToken(cleaned);
      }

      finish(resolve, { response: cleaned, duration });
    });

    child.on('error', (err) => {
      finish(reject, new Error(`Failed to start ${config.name}: ${err.message}`));
    });

    // The prompt goes in on standard input. A CLI that exits early closes the
    // pipe; that is reported by its exit code, not as a write error here.
    child.stdin.on('error', () => {});
    child.stdin.end(String(prompt));
  });
}

/**
 * Extract a human-readable error message from CLI stderr output.
 * CLIs often dump minified stack traces — find the actual error line.
 */
function extractErrorMessage(stderr) {
  if (!stderr) return '';
  const cleaned = stripAnsi(stderr).trim();
  // Look for common error patterns
  const patterns = [
    /Error:\s*(.+)/i,
    /error\s*[:\-]\s*(.+)/i,
    /quota/i,
    /unauthorized/i,
    /authentication/i,
    /API key/i,
    /rate limit/i,
    /not found/i,
  ];
  // Try to find a line with a recognizable error message
  const lines = cleaned.split('\n');
  for (const line of lines) {
    const trimmed = line.trim();
    // Skip minified JS lines (very long with no spaces, or starting with file://)
    if (trimmed.startsWith('file://') || (trimmed.length > 200 && !trimmed.includes('. '))) continue;
    for (const pat of patterns) {
      const m = trimmed.match(pat);
      if (m) {
        // Return the matched error line, capped at 200 chars
        return trimmed.length > 200 ? trimmed.slice(0, 200) + '...' : trimmed;
      }
    }
  }
  // Fallback: first non-minified line under 200 chars
  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed && !trimmed.startsWith('file://') && trimmed.length < 200) {
      return trimmed;
    }
  }
  return cleaned.slice(0, 200);
}

/**
 * Strip ANSI escape codes from a string
 */
function stripAnsi(str) {
  // eslint-disable-next-line no-control-regex
  return str.replace(/\x1B\[[0-9;]*[a-zA-Z]/g, '').replace(/\x1B\][^\x07]*\x07/g, '');
}

module.exports = { checkAvailability, availableDelegates, execute, DELEGATES, _winQuote: winQuote };
