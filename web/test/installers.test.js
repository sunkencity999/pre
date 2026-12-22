/**
 * The install, update and launch scripts for the three platforms.
 *
 * Nothing here installs anything. The scripts are checked the way a typo or a
 * stray character would break them on a user's machine:
 *   - shell scripts must parse (on macOS with /bin/bash, which is bash 3.2), and
 *     pass shellcheck where it is installed
 *   - PowerShell and batch files must be plain ASCII, and the PowerShell ones
 *     must parse when read the way Windows PowerShell 5.1 reads them
 *   - the three installers offer the same model choices and never take an API
 *     key from a command line
 * Two scripts are also run for real, in ways that touch nothing: the
 * installers' --help / bad-option handling, and pre-launch choosing the
 * terminal chat when PRE is set to a model the native CLI cannot use.
 * The Windows installer's Node.js download is run too, against a stand-in
 * for nodejs.org: by Windows PowerShell 5.1 on Windows, and by PowerShell 7
 * wherever that is installed. On Windows, Windows PowerShell is given the
 * module folders it inherits when a script is started from a PowerShell 7
 * window, where some of its own commands (Get-FileHash, Expand-Archive) are
 * missing or broken unless the script drops those folders first.
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const crypto = require('crypto');
const { spawnSync, execFile } = require('child_process');

const ROOT = path.join(__dirname, '..', '..');
const read = (rel) => fs.readFileSync(path.join(ROOT, rel), 'utf-8');
const has = (cmd, args = ['--version']) => {
  try { return spawnSync(cmd, args, { stdio: 'ignore' }).status === 0; } catch { return false; }
};

const POSIX = process.platform !== 'win32';
// macOS ships bash 3.2 as /bin/bash, and that is what runs these scripts there
const BASH = process.platform === 'darwin' ? '/bin/bash' : 'bash';
const HAVE_BASH = POSIX && has(BASH);
const HAVE_SHELLCHECK = POSIX && has('shellcheck');
const HAVE_PWSH = has('pwsh', ['-NoProfile', '-Command', 'exit 0']);

const SHELL_SCRIPTS = [
  'install.sh',
  'install-linux.sh',
  'update.sh',
  'web/pre-server.sh',
  'engine/pre-launch',
  'Launch PRE.command',
  'PRE Terminal.command',
  'web/launchers/install-launchers.sh',
  'web/launchers/macos/pre-desktop.sh',
  'web/launchers/macos/PRE Terminal.app/Contents/MacOS/pre-terminal',
  'Install PRE.command',
  'Update PRE.command',
  'scripts/setup-machine-awareness.sh',
];
// Kept free of shellcheck warnings (the machine-awareness script builds a
// variable name with eval, which shellcheck cannot follow)
const SHELLCHECK_CLEAN = SHELL_SCRIPTS.filter(f => f !== 'scripts/setup-machine-awareness.sh');
const POWERSHELL_SCRIPTS = ['install.ps1', 'update.ps1', 'web/pre-server.ps1', 'web/launchers/install-launchers.ps1', 'web/launchers/pre-app.ps1'];
const BATCH_FILES = ['install.cmd', 'Launch PRE.cmd', 'Update PRE.cmd', 'PRE CLI.cmd', 'PRE Tray.cmd'];

describe('shell scripts (macOS, Linux)', () => {
  const maybe = HAVE_BASH ? test : test.skip;

  maybe.each(SHELL_SCRIPTS)('%s parses', (file) => {
    const r = spawnSync(BASH, ['-n', path.join(ROOT, file)], { encoding: 'utf-8' });
    expect(r.stderr).toBe('');
    expect(r.status).toBe(0);
  });

  (HAVE_SHELLCHECK ? test : test.skip).each(SHELLCHECK_CLEAN)('%s has no shellcheck warnings', (file) => {
    const r = spawnSync('shellcheck', ['-S', 'warning', path.join(ROOT, file)], { encoding: 'utf-8' });
    expect(r.stdout).toBe('');
    expect(r.status).toBe(0);
  });

  test.each(SHELL_SCRIPTS)('%s has Unix line endings', (file) => {
    expect(read(file).includes('\r')).toBe(false);
  });
});

describe('PowerShell and batch files (Windows)', () => {
  // Windows PowerShell 5.1 reads a file without a byte-order mark as
  // Windows-1252, so one typographic dash or quote becomes a parse error.
  test.each([...POWERSHELL_SCRIPTS, ...BATCH_FILES])('%s is plain ASCII', (file) => {
    const bytes = fs.readFileSync(path.join(ROOT, file));
    const bad = [];
    let line = 1;
    for (const b of bytes) {
      if (b === 0x0a) line++;
      else if (b > 0x7e || (b < 0x20 && b !== 0x09 && b !== 0x0d)) { bad.push(line); if (bad.length > 4) break; }
    }
    expect(bad).toEqual([]);
  });

  (HAVE_PWSH ? test : test.skip)('the PowerShell scripts parse when read as Windows PowerShell 5.1 reads them', () => {
    const helper = path.join(__dirname, 'fixtures', 'parse-ps51.ps1');
    const r = spawnSync('pwsh', ['-NoProfile', '-File', helper, ...POWERSHELL_SCRIPTS.map(f => path.join(ROOT, f))], { encoding: 'utf-8' });
    const lines = r.stdout.trim().split(/\r?\n/).filter(Boolean);
    expect(lines.filter(l => !l.startsWith('ok'))).toEqual([]);
    expect(lines).toHaveLength(POWERSHELL_SCRIPTS.length);
  }, 60000);

  test('no script uses PowerShell 7-only syntax or the read-only $pid', () => {
    for (const file of POWERSHELL_SCRIPTS) {
      const code = read(file).split(/\r?\n/).filter(l => !l.trim().startsWith('#')).join('\n');
      expect(code).not.toMatch(/-AsHashtable/);
      expect(code).not.toMatch(/\?\?/);                 // null-coalescing
      expect(code).not.toMatch(/\$pid\s*=/i);           // automatic, read-only
    }
  });
});

describe('the same model choices on every platform', () => {
  const mac = read('install.sh');
  const linux = read('install-linux.sh');
  const win = read('install.ps1');

  test('each installer offers Ollama, llama.cpp, LM Studio and an API endpoint', () => {
    for (const sh of [mac, linux]) {
      for (const flag of ['--ollama', '--llamacpp', '--lmstudio', '--endpoint', '--endpoint-type', '--endpoint-model', '--endpoint-api-version', '--endpoint-context']) {
        expect(sh).toContain(flag);
      }
      expect(sh).toMatch(/1\).*Ollama/);
      expect(sh).toMatch(/2\).*llama\.cpp/);
      expect(sh).toMatch(/3\).*LM Studio/);
      expect(sh).toMatch(/4\).*API endpoint/);
    }
    for (const param of ['$LlamaCpp', '$LMStudio', '$Endpoint', '$EndpointType', '$EndpointModel', '$EndpointApiVersion', '$EndpointContext']) {
      expect(win).toContain(param);
    }
    expect(win).toMatch(/LM Studio/);
    expect(win).toMatch(/API endpoint/);
  });

  test('all three hand the endpoint questions to the same helper', () => {
    for (const script of [mac, linux, win]) {
      expect(script).toContain('setup-provider.js');
      expect(script).toMatch(/--kind/);
      expect(script).toMatch(/--current/);
    }
  });

  test('an API key is never put on a command line', () => {
    for (const script of [mac, linux, win]) {
      expect(script).toContain('PRE_PROVIDER_API_KEY');
      expect(script).not.toMatch(/--api-key/i);
      expect(script).not.toMatch(/-ApiKey\b/);
    }
    expect(read('web/setup-provider.js')).not.toMatch(/args\.(api_key|apiKey|key)\b/);
  });

  test('the context file is written only for a model on this machine', () => {
    // An endpoint's window is read from the endpoint when PRE starts
    expect(mac).toMatch(/if \[ "\$LOCAL_MODEL" = true \]; then\n\s+# Read at runtime[^\n]*\n\s+echo "\$OPTIMAL_CTX" > "\$HOME\/\.pre\/context"/);
    expect(linux).toMatch(/LOCAL_MODEL/);
  });

  test('Windows and Linux get llama.cpp through the release helper; a build that does not run falls back to Ollama', () => {
    for (const script of [linux, win]) {
      expect(script).toContain('llamacpp-release.js');
      expect(script).toMatch(/Using Ollama as the backend instead/);
    }
    expect(mac).toMatch(/Using Ollama as the backend instead/);
  });
});

describe('run for real, touching nothing', () => {
  const maybe = HAVE_BASH ? test : test.skip;
  let home;
  beforeEach(() => { home = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-installers-')); });
  afterEach(() => fs.rmSync(home, { recursive: true, force: true }));

  const sh = (file, args, env = {}) => spawnSync(BASH, [path.join(ROOT, file), ...args], {
    encoding: 'utf-8',
    input: '',
    env: { PATH: process.env.PATH, HOME: home, TERM: 'dumb', ...env },
    timeout: 30000,
  });

  maybe.each(['install.sh', 'install-linux.sh'])('%s --help lists the model options and exits 0', (file) => {
    const r = sh(file, ['--help']);
    expect(r.status).toBe(0);
    expect(r.stdout).toMatch(/--endpoint URL/);
    expect(r.stdout).toMatch(/PRE_PROVIDER_API_KEY/);
    expect(fs.readdirSync(home)).toEqual([]);
  });

  maybe.each(['install.sh', 'install-linux.sh'])('%s refuses an option it does not know, and endpoint details without an endpoint', (file) => {
    expect(sh(file, ['--no-such-option']).status).toBe(2);
    const r = sh(file, ['--endpoint-model', 'x']);
    expect(r.status).toBe(2);
    expect(r.stdout + r.stderr).toMatch(/--endpoint/);
    expect(fs.readdirSync(home)).toEqual([]);
  });

  maybe('pre-launch opens the terminal chat when PRE is set to an endpoint and the native CLI has no model', () => {
    fs.mkdirSync(path.join(home, '.pre'), { recursive: true });
    fs.writeFileSync(path.join(home, '.pre', 'connections.json'), JSON.stringify({
      _provider: { active: 'openai', openai: { base_url: 'http://127.0.0.1:9/v1', api_key: 'sk-not-printed', model: 'm' } },
    }));
    // --help: the terminal chat prints its usage and exits without contacting anything
    const r = sh('engine/pre-launch', ['--help']);
    expect(r.status).toBe(0);
    expect(r.stdout).toMatch(/Opening the terminal chat/);
    expect(r.stdout).toMatch(/pre-cli/);
    expect(r.stdout + r.stderr).not.toContain('sk-not-printed');
  });

  maybe('pre-server.sh --status says so when nothing is running', () => {
    const r = sh('web/pre-server.sh', ['--status'], { PRE_WEB_PORT: '59' });
    expect(r.status).toBe(1);
    expect(r.stdout).toMatch(/not running/);
  });
});

describe('Windows: installing Node.js', () => {
  const win = read('install.ps1');

  test('every winget install names the winget source', () => {
    // Without --source winget also searches the Microsoft Store source; where TLS
    // is inspected that source fails ("0x8a15005e : The server certificate did not
    // match any of the expected values") and winget then installs nothing.
    const lines = win.split(/\r?\n/).filter(l => /winget install\b/.test(l));
    expect(lines.length).toBeGreaterThan(0);
    for (const line of lines) expect(line).toMatch(/--source winget\b/);
    // the three packages go through the one helper
    for (const id of ['OpenJS.NodeJS.LTS', 'Ollama.Ollama', 'Gyan.FFmpeg']) {
      expect(win).toContain(`Install-WingetPackage "${id}"`);
    }
  });

  test('a failed or missing winget leads to the nodejs.org installer, checked before it is run', () => {
    expect(win).toMatch(/Download Node\.js LTS from nodejs\.org and install it\?/);
    const fn = win.slice(win.indexOf('function Install-NodeFromNodejsOrg {'));
    const body = fn.slice(0, fn.search(/^\}/m));
    expect(body.indexOf('SHASUMS256.txt')).toBeGreaterThan(0);
    expect(body.indexOf('Get-Sha256Hex')).toBeGreaterThan(body.indexOf('SHASUMS256.txt'));
    expect(body.indexOf('msiexec.exe')).toBeGreaterThan(body.indexOf('Get-Sha256Hex'));
  });

  // ── Windows PowerShell 5.1 as it is when started from a PowerShell 7 window ──
  // A .cmd launcher run in a PowerShell 7 window hands PowerShell 7's module
  // folders (PSModulePath) on to powershell.exe. Windows PowerShell then loads
  // PowerShell 7's copies of its own modules: Get-FileHash does not exist and
  // Expand-Archive fails. Each script started by a launcher therefore drops
  // those folders first.
  const WIN_SCRIPTS = ['install.ps1', 'update.ps1', 'web/pre-server.ps1', 'web/pre-tray.ps1', 'web/launchers/install-launchers.ps1', 'web/launchers/pre-app.ps1', 'web/src/tools/native/pre-uia.ps1'];
  const LAUNCHED = ['install.ps1', 'update.ps1', 'web/pre-server.ps1', 'web/pre-tray.ps1', 'web/launchers/install-launchers.ps1', 'web/launchers/pre-app.ps1'];
  const moduleFolderBlock = (text) => {
    const m = text.match(/^if \(\$PSVersionTable\.PSVersion\.Major -le 5 -and \$env:PSModulePath\) \{[\s\S]*?^\}/m);
    return m ? m[0] : '';
  };

  test("each script a launcher starts drops PowerShell 7's module folders, the same way", () => {
    const block = moduleFolderBlock(win);
    expect(block).toMatch(/Microsoft\.PowerShell\.Utility/);
    for (const rel of LAUNCHED) {
      const text = read(rel);
      expect({ rel, block: moduleFolderBlock(text) }).toEqual({ rel, block });
      // before anything that could load a module: only comments, param and plain settings come first
      const before = text.slice(0, text.indexOf(block));
      expect({ rel, early: /\b(Get-CimInstance|Expand-Archive|Add-Type|Import-Module)\b/.test(before.split(/\r?\n/).filter(l => !/^\s*#/.test(l)).join('\n')) }).toEqual({ rel, early: false });
    }
  });

  // PowerShell 7's module folders, as powershell.exe inherits them from it
  const ps7ModulePath = (() => {
    if (process.platform !== 'win32' || !HAVE_PWSH) return '';
    const r = spawnSync('pwsh', ['-NoProfile', '-Command', '$env:PSModulePath'], { encoding: 'utf-8' });
    return r.status === 0 ? r.stdout.trim() : '';
  })();
  const envFor = (shell, extra = {}) => {
    const env = { ...process.env, ...extra };
    if (shell === 'powershell.exe' && ps7ModulePath) {
      for (const k of Object.keys(env)) if (/^psmodulepath$/i.test(k)) delete env[k];
      env.PSModulePath = ps7ModulePath;
    }
    return env;
  };

  (ps7ModulePath ? test : test.skip)('started from a PowerShell 7 window, Windows PowerShell has every command the scripts call', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-ps51-'));
    try {
      const sample = path.join(dir, 'sample.bin');
      fs.writeFileSync(sample, Buffer.alloc(5000, 3));
      const probe = path.join(dir, 'probe.ps1');
      fs.writeFileSync(probe, [
        'param([string]$Root, [string]$Sample, [string]$Expected, [string]$Work)',
        '$ErrorActionPreference = "Stop"',
        moduleFolderBlock(win),   // what the scripts do first
        fnSource('Get-Sha256Hex'),
        'function Check($name, [scriptblock]$body) {',
        '    try { & $body | Out-Null; Write-Host "OK: $name" } catch { Write-Host "FAIL: ${name}: $($_.Exception.Message)" }',
        '}',
        '# 1. every cmdlet-style command (Get-Thing) the scripts call resolves; programs such as nvidia-smi are not PowerShell\'s',
        `foreach ($rel in @(${WIN_SCRIPTS.map(f => `"${f}"`).join(', ')})) {`,
        '    $errors = $null; $tokens = $null',
        '    $ast = [System.Management.Automation.Language.Parser]::ParseFile((Join-Path $Root $rel), [ref]$tokens, [ref]$errors)',
        '    $own = @($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true) | ForEach-Object { $_.Name })',
        '    $called = @($ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.CommandAst] }, $true) | ForEach-Object { $_.GetCommandName() } | Where-Object { $_ -cmatch "^[A-Z][a-z]+-[A-Z][A-Za-z0-9]+$" } | Sort-Object -Unique)',
        '    foreach ($c in $called) {',
        '        if ($own -contains $c) { continue }',
        '        if (-not (Get-Command $c -ErrorAction SilentlyContinue)) { Write-Host "MISSING: $c ($rel)" }',
        '    }',
        '}',
        'Write-Host "COMMANDS CHECKED"',
        '# 2. the ones that live in separate modules also load and run',
        'Check "sha256" { if ((Get-Sha256Hex $Sample) -ne $Expected) { throw "wrong checksum" } }',
        'Check "cim" { if (-not (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory) { throw "no value" } }',
        'Check "archive" {',
        '    Compress-Archive -Path $Sample -DestinationPath (Join-Path $Work "s.zip") -Force',
        '    Expand-Archive -Path (Join-Path $Work "s.zip") -DestinationPath (Join-Path $Work "out") -Force',
        '    if (-not (Test-Path (Join-Path (Join-Path $Work "out") "sample.bin"))) { throw "not unpacked" }',
        '}',
        'Check "listeners" { Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1 }',
        '',
      ].join('\r\n'));
      const r = spawnSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', probe,
        '-Root', ROOT, '-Sample', sample, '-Expected', crypto.createHash('sha256').update(fs.readFileSync(sample)).digest('hex'), '-Work', dir],
      { env: envFor('powershell.exe'), encoding: 'utf-8', timeout: 120000 });
      const out = `${r.stdout}\n${r.stderr}`;
      expect(out).toMatch(/COMMANDS CHECKED/);
      expect(out.split(/\r?\n/).filter(l => /^(MISSING|FAIL):/.test(l))).toEqual([]);
      for (const name of ['sha256', 'cim', 'archive', 'listeners']) expect(out).toContain(`OK: ${name}`);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 150000);

  // ── The download itself, run by real PowerShell against a stand-in nodejs.org ──
  const shells = [];
  if (process.platform === 'win32') shells.push('powershell.exe'); // Windows PowerShell 5.1
  if (HAVE_PWSH) shells.push('pwsh');

  const MSI = { x64: Buffer.alloc(3000, 7), arm64: Buffer.alloc(2000, 9) };
  const sha = (b) => crypto.createHash('sha256').update(b).digest('hex');
  let server;
  let base;
  let seen;
  let tmp;
  let script;

  const fnSource = (name) => {
    const m = win.match(new RegExp(`^function ${name} \\{[\\s\\S]*?^\\}`, 'm'));
    if (!m) throw new Error(`${name} not found in install.ps1`);
    return m[0];
  };

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      seen.push(req.url);
      let u = req.url.split('?')[0];
      const variant = (u.match(/^\/(badsum|nosums)\//) || [])[1];
      if (variant) u = u.slice(variant.length + 1);
      // The shape nodejs.org really has: the list names the .zip for both
      // processors but the .msi only for x64; the checksum list has both .msi files.
      if (u === '/index.json') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify([
          { version: 'v100.0.0', files: ['win-arm64-zip', 'win-x64-msi', 'win-x64-zip'], lts: false },
          { version: 'v99.1.0', files: ['linux-x64', 'win-arm64-7z', 'win-arm64-zip', 'win-x64-msi', 'win-x64-zip'], lts: 'Stand-in' },
          { version: 'v98.5.0', files: ['win-x64-msi', 'win-x64-zip'], lts: 'Older' },
        ]));
      }
      if (u === '/v99.1.0/SHASUMS256.txt' && variant !== 'nosums') {
        const x64 = variant === 'badsum' ? 'f'.repeat(64) : sha(MSI.x64);
        res.writeHead(200, { 'Content-Type': 'text/plain' });
        return res.end(`${sha(MSI.arm64)}  node-v99.1.0-arm64.msi\n${'1'.repeat(64)}  node-v99.1.0-linux-x64.tar.gz\n${x64}  node-v99.1.0-x64.msi\n`);
      }
      const msi = u.match(/^\/v99\.1\.0\/node-v99\.1\.0-(x64|arm64)\.msi$/);
      if (msi) {
        res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': MSI[msi[1]].length });
        return res.end(MSI[msi[1]]);
      }
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end('not found');
    });
    await new Promise(r => server.listen(0, '127.0.0.1', r));
    base = `http://127.0.0.1:${server.address().port}`;
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-node-dl-'));
    // The installer's own functions, with the Windows Installer replaced by a
    // recorder so that nothing is installed.
    script = path.join(tmp, 'run.ps1');
    fs.writeFileSync(script, [
      'param([string]$Dist, [string]$Arch)',
      '$ErrorActionPreference = "Stop"',
      'function Warn($msg) { Write-Host "WARN: $msg" }',
      fnSource('Get-RemoteFile'),
      fnSource('Get-Sha256Hex'),
      fnSource('Install-NodeFromNodejsOrg'),
      'function Start-Process {',
      '    param($FilePath, $ArgumentList, [switch]$Wait, [switch]$PassThru)',
      '    $file = "$($ArgumentList[1])".Trim([char]34)',
      '    Write-Host "RUN: $FilePath $($ArgumentList[0]) $(Split-Path -Leaf $file) size=$((Get-Item $file).Length)"',
      '    return [pscustomobject]@{ ExitCode = 0 }',
      '}',
      '$env:PRE_NODE_DIST_URL = $Dist',
      '$env:PROCESSOR_ARCHITECTURE = $Arch',
      '$result = Install-NodeFromNodejsOrg',
      'Write-Host "RESULT: $result"',
      '',
    ].join('\r\n'));
  });

  afterAll((done) => {
    fs.rmSync(tmp, { recursive: true, force: true });
    server.close(done);
  });

  beforeEach(() => {
    seen = [];
    // a download left behind by one failing test must not fail the next
    for (const f of fs.readdirSync(tmp)) if (f.endsWith('.msi')) fs.rmSync(path.join(tmp, f), { force: true });
  });

  // Not spawnSync: the stand-in server lives in this process and has to answer meanwhile
  const run = (shell, dist, arch) => new Promise((resolve) => {
    const args = ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', script, '-Dist', dist, '-Arch', arch];
    execFile(shell, args, { env: envFor(shell, { TEMP: tmp, TMP: tmp }), encoding: 'utf-8', timeout: 90000 }, (err, stdout, stderr) => {
      resolve({ out: `${stdout}\n${stderr}`, code: err ? err.code : 0 });
    });
  });

  const each = shells.length ? describe.each(shells) : describe.skip.each(['(no PowerShell here)']);
  each('the nodejs.org download, run by %s', (shell) => {
    test('takes the newest LTS release, checks the file and only then runs it', async () => {
      const r = await run(shell, base, 'AMD64');
      expect(r.out).toMatch(/Downloading Node\.js v99\.1\.0 \(LTS\)/);
      expect(r.out).toMatch(/RUN: msiexec\.exe \/i node-v99\.1\.0-x64\.msi size=3000/);
      expect(r.out).toMatch(/RESULT: True/);
      expect(seen).toEqual(['/index.json', '/v99.1.0/SHASUMS256.txt', '/v99.1.0/node-v99.1.0-x64.msi']);
      expect(fs.readdirSync(tmp).filter(f => f.endsWith('.msi'))).toEqual([]); // removed afterwards
    }, 120000);

    test('an ARM64 machine gets the ARM64 installer, which the release list does not name', async () => {
      const r = await run(shell, base, 'ARM64');
      expect(r.out).toMatch(/RUN: msiexec\.exe \/i node-v99\.1\.0-arm64\.msi size=2000/);
      expect(r.out).toMatch(/RESULT: True/);
    }, 120000);

    test('a file that does not match the published checksum is not run', async () => {
      const r = await run(shell, `${base}/badsum`, 'AMD64');
      expect(r.out).toMatch(/WARN: The Node\.js download does not match the checksum/);
      expect(r.out).not.toMatch(/RUN:/);
      expect(r.out).toMatch(/RESULT: False/);
      expect(fs.readdirSync(tmp).filter(f => f.endsWith('.msi'))).toEqual([]);
    }, 120000);

    test('without a checksum list nothing is downloaded', async () => {
      const r = await run(shell, `${base}/nosums`, 'AMD64');
      expect(r.out).toMatch(/WARN: Could not read the checksum list/);
      expect(r.out).toMatch(/RESULT: False/);
      expect(seen.filter(u => u.endsWith('.msi'))).toEqual([]);
    }, 120000);

    test('a release list that cannot be reached is reported, not thrown', async () => {
      const r = await run(shell, 'http://127.0.0.1:9', 'AMD64');
      expect(r.out).toMatch(/WARN: Could not read the Node\.js release list/);
      expect(r.out).toMatch(/RESULT: False/);
    }, 120000);
  });
});
