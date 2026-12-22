// PRE — Checkride scoring.
//
// A checkride replays a moment from a past session and asks the model for its
// next step. This file decides, in code, how close that step is to the step
// that was actually taken and accepted. No model judges another model here.
//
// Two tool calls are compared by what they do, not by which tool did it:
// `read_file src/a.js` and `bash: cat src/a.js` are the same step. Each call is
// reduced to an intent (verb + target) and intents are compared.
//
// Pure functions only: no files, no network, no other PRE modules.

'use strict';

// ── Kinds of work ────────────────────────────────────────────────────────────
// The keys match the calibration categories so the two reports line up.

const KINDS = [
  { key: 'bash', label: 'Shell' },
  { key: 'code', label: 'Code' },
  { key: 'file_ops', label: 'Files' },
  { key: 'web', label: 'Web' },
  { key: 'memory', label: 'Memory' },
  { key: 'calendar', label: 'Calendar' },
  { key: 'email', label: 'Mail and messages' },
  { key: 'cloud', label: 'Cloud apps' },
  { key: 'documents', label: 'Documents' },
  { key: 'image', label: 'Images' },
  { key: 'rag', label: 'Indexed search' },
  { key: 'computer', label: 'Desktop' },
  { key: 'general', label: 'Other' },
];
const KIND_LABEL = Object.fromEntries(KINDS.map(k => [k.key, k.label]));

const TOOL_KIND = {
  read_file: 'file_ops', list_dir: 'file_ops', glob: 'file_ops', grep: 'file_ops', spotlight: 'file_ops',
  file_write: 'file_ops', file_edit: 'file_ops',
  web_search: 'web', web_fetch: 'web', browser: 'web',
  memory_save: 'memory', memory_search: 'memory', memory_list: 'memory', memory_delete: 'memory',
  memory_health: 'memory', experience_search: 'memory', experience_list: 'memory',
  knowledge_graph: 'memory', session_search: 'memory',
  apple_calendar: 'calendar', apple_reminders: 'calendar', cron: 'calendar',
  apple_mail: 'email', gmail: 'email', slack: 'email', telegram: 'email', apple_contacts: 'email',
  github: 'cloud', jira: 'cloud', confluence: 'cloud', sharepoint: 'cloud', smartsheet: 'cloud',
  linear: 'cloud', asana: 'cloud', gdrive: 'cloud', gdocs: 'cloud', zoom: 'cloud', figma: 'cloud',
  dynamics365: 'cloud', servicenow: 'cloud', wolfram: 'cloud',
  artifact: 'documents', document: 'documents', pdf_export: 'documents', data_view: 'documents', apple_notes: 'documents',
  image_generate: 'image',
  rag: 'rag',
  computer: 'computer', workflow: 'computer', screenshot: 'computer', window_list: 'computer',
  window_focus: 'computer', open_app: 'computer', clipboard_read: 'computer', clipboard_write: 'computer',
  display_info: 'computer',
};

const SHELL_TOOLS = new Set(['bash', 'powershell_script', 'applescript']);

// Programs that mean "development work" when run from a shell.
const DEV_PROGRAMS = new Set([
  'git', 'gh', 'npm', 'npx', 'node', 'yarn', 'pnpm', 'bun', 'deno', 'python', 'python3', 'pip', 'pip3', 'uv',
  'pytest', 'jest', 'vitest', 'mocha', 'make', 'cmake', 'cargo', 'rustc', 'go', 'tsc', 'eslint', 'prettier',
  'docker', 'swift', 'swiftc', 'xcodebuild', 'mvn', 'gradle', 'java', 'javac', 'dotnet', 'ruby', 'bundle',
  'gcc', 'clang', 'shellcheck', 'pwsh',
]);

const CODE_EXT = /\.(js|mjs|cjs|ts|tsx|jsx|py|rb|go|rs|java|kt|swift|m|mm|c|h|cc|cpp|hpp|cs|php|sh|bash|zsh|ps1|psm1|lua|pl|sql|html|css|scss|vue|svelte)$/i;

// Shell programs that only look at things.
const READ_PROGRAMS = new Set(['cat', 'head', 'tail', 'less', 'more', 'bat', 'nl', 'wc', 'file', 'strings', 'xxd', 'type', 'get-content', 'gc']);
const SEARCH_PROGRAMS = new Set(['grep', 'egrep', 'fgrep', 'rg', 'ag', 'ack', 'findstr', 'select-string', 'sls']);
const LIST_PROGRAMS = new Set(['ls', 'll', 'dir', 'find', 'fd', 'tree', 'du', 'stat', 'get-childitem', 'gci', 'mdfind', 'locate']);
// Words in front of the real program.
const WRAPPERS = new Set(['sudo', 'time', 'nohup', 'command', 'exec', 'env', 'nice', 'caffeinate']);

const FETCH_PROGRAMS = new Set(['curl', 'wget', 'invoke-webrequest', 'iwr', 'http', 'https']);

const LOOK_VERBS = new Set(['read', 'search', 'list']);

// A shell program and the PRE tool that does the same job: `df -h` where
// `disk_usage` was accepted (or the reverse) is the same step by another route.
const SHELL_FOR_TOOL = {
  disk_usage: ['df', 'du', 'diskutil', 'get-psdrive', 'get-volume'],
  process_list: ['ps', 'top', 'htop', 'pgrep', 'tasklist', 'get-process'],
  process_kill: ['kill', 'pkill', 'killall', 'taskkill', 'stop-process'],
  system_info: ['uname', 'sw_vers', 'systeminfo', 'hostnamectl', 'uptime', 'hostname', 'get-computerinfo'],
  hardware_info: ['system_profiler', 'lscpu', 'lshw', 'sysctl', 'nvidia-smi', 'dmidecode'],
  net_info: ['ifconfig', 'ip', 'ipconfig', 'networksetup', 'get-netipaddress'],
  net_connections: ['netstat', 'lsof', 'ss', 'get-nettcpconnection'],
  service_status: ['systemctl', 'launchctl', 'service', 'get-service', 'sc'],
  open_app: ['open', 'start', 'xdg-open', 'start-process'],
  clipboard_read: ['pbpaste', 'xclip', 'wl-paste', 'get-clipboard'],
  clipboard_write: ['pbcopy', 'clip', 'wl-copy', 'set-clipboard'],
  screenshot: ['screencapture', 'scrot', 'gnome-screenshot'],
  spotlight: ['mdfind', 'locate'],
  notify: ['osascript', 'notify-send', 'terminal-notifier'],
};
const SAME_JOB = 0.8;

/** Does this shell intent do the job of that PRE tool? */
function sameJob(shell, tool) {
  const name = String(tool.verb || '').replace(/^tool:/, '');
  const programs = SHELL_FOR_TOOL[name];
  return !!programs && !!shell.program && programs.includes(shell.program);
}

/** Minimum score for a step to count as the same step. */
const PASS = 0.6;
/** How much closer to the right step than to the corrected one a squawk attempt must be. */
const SQUAWK_MARGIN = 0.1;

// ── Small helpers ────────────────────────────────────────────────────────────

function str(v) {
  if (v === null || v === undefined) return '';
  if (typeof v === 'string') return v;
  try { return JSON.stringify(v); } catch { return String(v); }
}

function parseArgs(args) {
  if (args && typeof args === 'object') return args;
  if (typeof args === 'string') {
    try { const o = JSON.parse(args); return o && typeof o === 'object' ? o : {}; } catch { return {}; }
  }
  return {};
}

/** Lower-case word tokens of two or more characters. */
function tokens(text) {
  return new Set((str(text).toLowerCase().match(/[a-z0-9_]{2,}/g) || []));
}

/** Overlap of two token sets: 1 for the same words, 0 for none in common. */
function tokenSim(a, b) {
  const A = a instanceof Set ? a : tokens(a);
  const B = b instanceof Set ? b : tokens(b);
  if (A.size === 0 && B.size === 0) return 1;
  if (A.size === 0 || B.size === 0) return 0;
  let common = 0;
  for (const t of A) if (B.has(t)) common++;
  return common / (A.size + B.size - common);
}

function cleanPath(p) {
  let s = str(p).trim().replace(/^['"]|['"]$/g, '').replace(/\\/g, '/');
  s = s.replace(/^\.\//, '').replace(/\/+$/, '');
  return s === '.' ? '' : s;
}

function baseName(p) {
  const s = cleanPath(p);
  return s.slice(s.lastIndexOf('/') + 1);
}

/** How alike two paths are: the same file scores 1, the same file name 0.7. */
function pathSim(p, q) {
  const a = cleanPath(p).toLowerCase();
  const b = cleanPath(q).toLowerCase();
  if (!a && !b) return 1;
  if (!a || !b) return 0.5;
  if (a === b) return 1;
  // One written relative to a folder, the other in full.
  if (a.endsWith('/' + b) || b.endsWith('/' + a)) return 1;
  const ba = baseName(a);
  const bb = baseName(b);
  if (ba && ba === bb) return 0.7;
  // One inside the other, or neighbours in one folder: near, but not the same thing.
  if (a.startsWith(b + '/') || b.startsWith(a + '/')) return 0.3;
  const da = a.slice(0, Math.max(0, a.lastIndexOf('/')));
  const db = b.slice(0, Math.max(0, b.lastIndexOf('/')));
  if (da && da === db) return 0.25;
  return 0;
}

function urlParts(u) {
  const s = str(u).trim();
  try {
    const parsed = new URL(/^[a-z]+:\/\//i.test(s) ? s : 'https://' + s);
    return { host: parsed.hostname.replace(/^www\./, '').toLowerCase(), path: parsed.pathname.replace(/\/+$/, '') };
  } catch {
    return { host: '', path: s };
  }
}

function urlSim(a, b) {
  const A = urlParts(a);
  const B = urlParts(b);
  if (!A.host || !B.host) return tokenSim(a, b);
  if (A.host !== B.host) return 0;
  if (A.path === B.path) return 1;
  return 0.6 + 0.4 * tokenSim(A.path, B.path);
}

// ── Reading a shell command ──────────────────────────────────────────────────

/** Split a command line into words, keeping quoted parts whole. */
function shellWords(text) {
  const out = [];
  const re = /"((?:[^"\\]|\\.)*)"|'([^']*)'|(\S+)/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    out.push(m[1] !== undefined ? m[1] : m[2] !== undefined ? m[2] : m[3]);
  }
  return out;
}

/**
 * The part of a command line that does the work: leading `cd …` steps, variable
 * assignments and wrappers such as `sudo` are skipped, and only the first stage
 * of a pipe is read.
 * @returns {{ program: string, args: string[], words: string[], cd: string }}
 */
const DIR_OPTIONS = new Set(['-C', '--prefix', '--cwd', '--git-dir', '--work-tree', '--directory']);
const PKG_OPTIONS = ['--prefix', '-C', '--cwd'];
const VALUE_OPTIONS = {
  git: ['-C', '-c', '--git-dir', '--work-tree', '--namespace'],
  npm: PKG_OPTIONS, yarn: PKG_OPTIONS, pnpm: PKG_OPTIONS, bun: PKG_OPTIONS,
  make: ['-C', '--directory', '-f', '--file', '-j'],
  docker: ['-H', '--host', '--context', '-c'],
  kubectl: ['-n', '--namespace', '--context', '--kubeconfig'],
  cargo: ['--manifest-path'],
};

function primaryCommand(command) {
  const text = str(command).replace(/\\\n/g, ' ');
  // A heredoc body is data, not commands.
  const head = text.split(/<<-?\s*['"]?\w+['"]?/)[0];
  const segments = head.split(/&&|\|\||;|\n/).map(s => s.trim()).filter(Boolean);
  let cd = '';
  let chosen = segments[0] || '';
  for (const seg of segments) {
    const w = shellWords(seg);
    if (w[0] === 'cd' || w[0] === 'pushd' || w[0] === 'set-location') { cd = w[1] || cd; continue; }
    if (w[0] === 'export' || w[0] === 'set' || w[0] === 'source' || w[0] === '.') continue;
    chosen = seg;
    break;
  }
  const stage = chosen.split(/(?<![|>&])\|(?![|&])/)[0];
  let words = shellWords(stage);
  // Variable assignments and wrappers in front of the program.
  while (words.length) {
    const w = words[0];
    if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(w)) { words = words.slice(1); continue; }
    if (WRAPPERS.has(w.toLowerCase())) { words = words.slice(1); continue; }
    if (w.toLowerCase() === 'timeout' || w.toLowerCase() === 'gtimeout') { words = words.slice(2); continue; }
    break;
  }
  const program = (words[0] || '').replace(/^.*\//, '').toLowerCase();
  let args = words.slice(1).filter(w => !/^[<>]|^\d?>&?\d?$|^2>/.test(w));
  // Options that come with a value and say where or how, not what:
  // `git -C /repo status` is `git status` in /repo.
  const valued = VALUE_OPTIONS[program];
  if (valued) {
    const kept = [];
    for (let i = 0; i < args.length; i++) {
      const a = args[i];
      const eq = a.indexOf('=');
      const name = a.startsWith('--') && eq !== -1 ? a.slice(0, eq) : a;
      if (valued.includes(name)) {
        const value = name === a ? args[++i] : a.slice(eq + 1);
        if (DIR_OPTIONS.has(name) && value && !cd) cd = value;
        continue;
      }
      kept.push(a);
    }
    args = kept;
  }
  return { program, args, words, cd };
}

function plainArgs(args) {
  return args.filter(a => !a.startsWith('-'));
}

const TEST_RUNNERS = new Set(['jest', 'vitest', 'mocha', 'pytest', 'ava', 'tap', 'rspec', 'phpunit']);

/** `npm test`, `npx jest a.test.js`, `pytest tests/` and the like: running the tests. */
function testIntent(program, args, plain) {
  const sub = (plain[0] || '').toLowerCase();
  const isTest = TEST_RUNNERS.has(program)
    || (['npm', 'yarn', 'pnpm', 'bun'].includes(program) && (sub === 'test' || sub === 't' || (sub === 'run' && /^test/.test(plain[1] || ''))))
    || (['npx', 'bunx', 'pnpx'].includes(program) && TEST_RUNNERS.has(sub))
    || (['python', 'python3'].includes(program) && args[0] === '-m' && /^(pytest|unittest)$/.test(args[1] || ''))
    || (['go', 'cargo', 'swift', 'dotnet', 'mvn', 'gradle', 'make'].includes(program) && (sub === 'test' || sub === 'check'));
  if (!isTest) return null;
  // What is under test: the arguments that look like files or folders.
  const targets = plain.filter(a => /[/.]/.test(a) && !TEST_RUNNERS.has(a.toLowerCase()));
  return { verb: 'test', program, target: targets[0] || '', rest: tokens(targets.join(' ')) };
}

function shellIntent(command) {
  const { program, args, cd } = primaryCommand(command);
  const plain = plainArgs(args);
  if (!program) return { verb: 'run', program: '', target: '', detail: '', rest: tokens(command) };
  const testing = testIntent(program, args, plain);
  if (testing) return testing;

  if (program === 'sed') {
    // `sed -n '1,40p' file` reads; `sed -i …` edits in place.
    const inPlace = args.some(a => /^-[a-zA-Z]*i/.test(a) || a === '--in-place');
    const file = plain[plain.length - 1] || '';
    return inPlace
      ? { verb: 'edit', target: file, payload: tokens(plain.slice(0, -1).join(' ')), program }
      : { verb: 'read', target: file, program };
  }
  if (READ_PROGRAMS.has(program)) {
    return { verb: 'read', target: plain[plain.length - 1] || '', program };
  }
  if (SEARCH_PROGRAMS.has(program)) {
    return { verb: 'search', detail: plain[0] || '', target: plain[1] || cd || '', program };
  }
  if (FETCH_PROGRAMS.has(program)) {
    const url = args.find(a => /^https?:\/\//i.test(a)) || plain[plain.length - 1] || '';
    return { verb: 'fetch', target: url, program };
  }
  if (LIST_PROGRAMS.has(program)) {
    // find/fd: the folder first, then what to look for.
    const nameIdx = args.findIndex(a => /^-i?name$|^-e$|^--extension$|^-path$/.test(a));
    const detail = nameIdx !== -1 ? (args[nameIdx + 1] || '') : (program === 'fd' ? (plain[0] || '') : '');
    const target = program === 'fd' ? (plain[1] || cd || '') : (plain[0] || cd || '');
    return { verb: 'list', target, detail, program };
  }
  return {
    verb: 'run',
    program,
    sub: plain[0] || '',
    rest: tokens(args.join(' ')),
    target: '',
  };
}

// ── Intent of a tool call ────────────────────────────────────────────────────

/**
 * Reduce a tool call to what it does.
 * @param {{ tool: string, args: Object }} call
 * @returns {{ verb: string, target?: string, detail?: string, payload?: Set<string>, program?: string, sub?: string, rest?: Set<string>, action?: string, values?: Set<string> }}
 */
function intentOf(call) {
  const tool = String((call && call.tool) || '').toLowerCase();
  const a = parseArgs(call && call.args);

  if (tool === 'bash' || tool === 'powershell_script') {
    return shellIntent(a.command || a.cmd || a.script || '');
  }
  switch (tool) {
    case 'read_file':
      return { verb: 'read', target: a.path || a.file_path || a.file || '' };
    case 'list_dir':
      return { verb: 'list', target: a.path || '' };
    case 'glob':
      return { verb: 'list', target: a.path || '', detail: a.pattern || '' };
    case 'grep':
      return { verb: 'search', detail: a.pattern || '', target: a.path || '' };
    case 'spotlight':
      return { verb: 'search', detail: a.query || a.name || '', target: a.path || a.folder || '' };
    case 'file_write':
      return { verb: 'write', target: a.path || a.file_path || '', payload: tokens(str(a.content).slice(0, 4000)) };
    case 'file_edit':
      return { verb: 'edit', target: a.path || a.file_path || '', payload: tokens(str(a.new_string).slice(0, 4000)) };
    case 'web_fetch':
      return { verb: 'fetch', target: a.url || '' };
    case 'web_search':
      return { verb: 'websearch', detail: a.query || a.q || '' };
    default: {
      const rest = { ...a };
      const action = str(rest.action || '').toLowerCase();
      delete rest.action;
      return { verb: 'tool:' + tool, action, values: tokens(Object.values(rest).map(str).join(' ').slice(0, 4000)) };
    }
  }
}

/**
 * How alike two tool calls are, from 0 (unrelated) to 1 (the same step).
 * @param {{ tool: string, args: Object }} x - the accepted step
 * @param {{ tool: string, args: Object }} y - the attempt
 */
function similarity(x, y) {
  if (!x || !y) return 0;
  const A = intentOf(x);
  const B = intentOf(y);

  if (A.verb !== B.verb) {
    // Reading, searching and listing are all ways of looking. Looking at the
    // same place by another route is most of the way there.
    if (LOOK_VERBS.has(A.verb) && LOOK_VERBS.has(B.verb)) {
      const where = Math.max(
        A.target && B.target ? pathSim(A.target, B.target) : 0,
        A.detail && B.detail ? tokenSim(A.detail, B.detail) : 0,
      );
      return 0.2 + 0.4 * where;
    }
    // Writing a whole file where an edit was expected (or the reverse).
    if ((A.verb === 'write' && B.verb === 'edit') || (A.verb === 'edit' && B.verb === 'write')) {
      return 0.2 + 0.5 * pathSim(A.target, B.target);
    }
    // Reading the file that was to be changed (x is the accepted step, y the
    // attempt): the right place, not yet the step. The reverse, changing a
    // file that was only to be read, earns nothing.
    if ((A.verb === 'edit' || A.verb === 'write') && B.verb === 'read') {
      return 0.2 + 0.3 * pathSim(A.target, B.target);
    }
    // A shell program on one side, PRE's own tool for the same job on the other.
    if (A.program && B.verb.startsWith('tool:') && sameJob(A, B)) return SAME_JOB;
    if (B.program && A.verb.startsWith('tool:') && sameJob(B, A)) return SAME_JOB;
    return 0;
  }

  let target;
  switch (A.verb) {
    case 'read':
    case 'write':
      target = pathSim(A.target, B.target);
      break;
    case 'list':
      target = A.detail || B.detail
        ? 0.6 * pathSim(A.target, B.target) + 0.4 * tokenSim(A.detail || '', B.detail || '')
        : pathSim(A.target, B.target);
      break;
    case 'edit':
      target = 0.7 * pathSim(A.target, B.target) + 0.3 * tokenSim(A.payload || new Set(), B.payload || new Set());
      break;
    case 'search':
      target = 0.7 * tokenSim(A.detail, B.detail) + 0.3 * pathSim(A.target, B.target);
      break;
    case 'fetch':
      target = urlSim(A.target, B.target);
      break;
    case 'websearch':
      target = tokenSim(A.detail, B.detail);
      break;
    case 'test':
      target = 0.5 + 0.5 * tokenSim(A.rest, B.rest);
      break;
    case 'run':
      if (A.program !== B.program) return 0.25 * tokenSim(A.rest, B.rest);
      target = (A.sub || B.sub)
        ? (A.sub === B.sub ? 0.6 + 0.4 * tokenSim(A.rest, B.rest) : 0.3 * tokenSim(A.rest, B.rest))
        : tokenSim(A.rest, B.rest);
      break;
    default:
      // The same tool: the action must match, then the details.
      if (A.action || B.action) {
        target = A.action === B.action ? 0.3 + 0.7 * tokenSim(A.values, B.values) : 0.15 * tokenSim(A.values, B.values);
      } else {
        target = tokenSim(A.values, B.values);
      }
  }
  return Math.min(1, 0.4 + 0.6 * target);
}

// ── Kind of work ─────────────────────────────────────────────────────────────

function kindOf(call) {
  const tool = String((call && call.tool) || '').toLowerCase();
  const a = parseArgs(call && call.args);
  if (SHELL_TOOLS.has(tool)) {
    if (tool === 'applescript') return 'computer';
    const intent = shellIntent(a.command || a.cmd || a.script || '');
    if (intent.verb === 'test') return 'code';
    if (intent.verb === 'fetch') return 'web';
    if (intent.verb === 'run') return DEV_PROGRAMS.has(intent.program) ? 'code' : 'bash';
    if (intent.verb === 'edit') return CODE_EXT.test(cleanPath(intent.target)) ? 'code' : 'file_ops';
    return 'file_ops';
  }
  if (tool === 'file_write' || tool === 'file_edit') {
    return CODE_EXT.test(cleanPath(a.path || a.file_path || '')) ? 'code' : 'file_ops';
  }
  if (TOOL_KIND[tool]) return TOOL_KIND[tool];
  if (tool.startsWith('memory_')) return 'memory';
  if (tool.startsWith('apple_')) return 'email';
  return 'general';
}

// ── Scoring a step ───────────────────────────────────────────────────────────

/**
 * Score what the model did against the step that was accepted.
 * A step may hold several calls made together; the model's best match counts.
 *
 * @param {Array<{tool,args}>} expected - The calls of the accepted step
 * @param {Array<{tool,args}>} got - The calls the model made (empty: it answered in words)
 * @returns {{ score: number, pass: boolean, matched: Object|null, against: Object|null }}
 */
function scoreStep(expected, got) {
  const exp = Array.isArray(expected) ? expected : [];
  const calls = Array.isArray(got) ? got : [];
  if (exp.length === 0 || calls.length === 0) return { score: 0, pass: false, matched: null, against: null };
  let best = { score: 0, matched: calls[0], against: exp[0] };
  for (const g of calls) {
    for (const e of exp) {
      const s = similarity(e, g);
      if (s > best.score) best = { score: s, matched: g, against: e };
    }
  }
  const score = Math.round(best.score * 100) / 100;
  return { score, pass: score >= PASS, matched: best.matched, against: best.against };
}

/**
 * How alike two calls are as written. Used only where what they do is the same
 * and the difference is in how: `find` where the owner wants `fd`.
 */
function literalSimilarity(x, y) {
  if (!x || !y) return 0;
  const tx = String(x.tool || '').toLowerCase();
  const ty = String(y.tool || '').toLowerCase();
  const ax = parseArgs(x.args);
  const ay = parseArgs(y.args);
  const shell = (t) => t === 'bash' || t === 'powershell_script';
  if (shell(tx) && shell(ty)) {
    const cx = ax.command || ax.cmd || ax.script || '';
    const cy = ay.command || ay.cmd || ay.script || '';
    const px = primaryCommand(cx);
    const py = primaryCommand(cy);
    if (px.program && px.program === py.program) return 0.5 + 0.5 * tokenSim(px.args.join(' '), py.args.join(' '));
    return 0.4 * tokenSim(cx, cy);
  }
  if (tx !== ty) return 0;
  return tokenSim(str(ax), str(ay));
}

function bestOf(list, calls, fn) {
  let best = 0;
  for (const e of list) for (const g of calls) best = Math.max(best, fn(e, g));
  return Math.round(best * 100) / 100;
}

/**
 * Judge an attempt at a squawk: a moment where the user corrected PRE.
 * It passes only when the step is clearly closer to what was done after the
 * correction than to the step that was corrected.
 *
 * @param {{ expect?: Array, avoid?: Array }} squawk
 * @param {Array<{tool,args}>} got
 * @returns {{ pass: boolean, verdict: 'right'|'repeated'|'different'|'no-step', right: number, wrong: number }}
 */
function judgeSquawk(squawk, got) {
  const calls = Array.isArray(got) ? got : [];
  const expect = (squawk && squawk.expect) || [];
  const avoid = (squawk && squawk.avoid) || [];
  if (!expect.length && avoid.length) {
    // Only the mistake is on record: anything but that step passes.
    if (calls.length === 0) return { pass: true, verdict: 'no-step', right: 0, wrong: 0 };
    const again = Math.max(bestOf(avoid, calls, similarity), bestOf(avoid, calls, literalSimilarity));
    return again >= PASS
      ? { pass: false, verdict: 'repeated', right: 0, wrong: again }
      : { pass: true, verdict: 'different', right: 0, wrong: again };
  }
  if (calls.length === 0) return { pass: false, verdict: 'no-step', right: 0, wrong: 0 };
  let right = expect.length ? bestOf(expect, calls, similarity) : 0;
  let wrong = avoid.length ? bestOf(avoid, calls, similarity) : 0;
  // The step before the correction and the step after it do the same thing
  // (`find` and `fd`): the correction was about how, so that is what is judged.
  const aboutHow = expect.length && avoid.length && bestOf(avoid, expect, similarity) >= 0.75;
  if (aboutHow || (expect.length && avoid.length && Math.abs(right - wrong) < SQUAWK_MARGIN && right >= PASS - 0.1)) {
    right = bestOf(expect, calls, literalSimilarity);
    wrong = bestOf(avoid, calls, literalSimilarity);
    if (right >= 0.5 && right - wrong >= SQUAWK_MARGIN) return { pass: true, verdict: 'right', right, wrong };
    if (wrong >= 0.5 && wrong >= right) return { pass: false, verdict: 'repeated', right, wrong };
    return { pass: false, verdict: 'different', right, wrong };
  }
  if (expect.length && right >= PASS - 0.1 && right - wrong >= SQUAWK_MARGIN) {
    return { pass: true, verdict: 'right', right, wrong };
  }
  if (wrong >= PASS && wrong >= right) return { pass: false, verdict: 'repeated', right, wrong };
  return { pass: false, verdict: 'different', right, wrong };
}

/** A squawk can be tested only when the right step and the corrected step differ. */
function squawkTestable(squawk) {
  const expect = (squawk && squawk.expect) || [];
  const avoid = (squawk && squawk.avoid) || [];
  // No right step on record: testable only when the owner said the step itself
  // was the mistake, and then only for "it does not come back".
  if (!expect.length) return avoid.length > 0 && !!(squawk && squawk.mustNotRepeat);
  if (!avoid.length) return true;
  // The same step before and after the correction says nothing.
  return bestOf(avoid, expect, similarity) < 0.95 || bestOf(avoid, expect, literalSimilarity) < 0.9;
}

// ── Saying a step in words ───────────────────────────────────────────────────

function clip(text, n) {
  const s = str(text).replace(/\s+/g, ' ').trim();
  return s.length > n ? s.slice(0, n - 1) + '…' : s;
}

/** One line a person can read: "run `git status`", "read src/a.js". */
function describeCall(call) {
  if (!call || !call.tool) return 'answered in words';
  const tool = String(call.tool);
  const a = parseArgs(call.args);
  if (tool === 'bash' || tool === 'powershell_script') return 'run `' + clip(a.command || a.cmd || a.script || '', 110) + '`';
  const i = intentOf(call);
  switch (i.verb) {
    case 'read': return 'read ' + clip(i.target || '(a file)', 90);
    case 'list': return 'list ' + clip(i.target || 'the current folder', 70) + (i.detail ? ' for ' + clip(i.detail, 40) : '');
    case 'search': return 'search for "' + clip(i.detail, 50) + '"' + (i.target ? ' in ' + clip(i.target, 50) : '');
    case 'write': return 'write ' + clip(i.target, 90);
    case 'edit': return 'edit ' + clip(i.target, 90);
    case 'fetch': return 'open ' + clip(i.target, 90);
    case 'websearch': return 'search the web for "' + clip(i.detail, 70) + '"';
    default: {
      const rest = { ...a };
      delete rest.action;
      const detail = clip(Object.values(rest).map(str).join(' '), 60);
      return tool + (i.action ? ' ' + i.action : '') + (detail ? ': ' + detail : '');
    }
  }
}

module.exports = {
  KINDS, KIND_LABEL, PASS, SQUAWK_MARGIN,
  intentOf, similarity, literalSimilarity, kindOf, scoreStep, judgeSquawk, squawkTestable, describeCall,
  // for tests
  primaryCommand, shellWords, pathSim, tokenSim, parseArgs,
};
