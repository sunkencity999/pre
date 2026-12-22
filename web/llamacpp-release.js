#!/usr/bin/env node
// PRE — which llama.cpp files to download for this machine.
//
// The Windows and Linux installers run this (macOS uses Homebrew). It needs
// Node.js and nothing else. It answers with one JSON line:
//
//   { "tag": "b13368", "files": [ { "name", "url", "sizeMB" }, ... ], "note": "" }
//
// "files" is empty when nothing suitable exists; "note" then says why.
//
//   node llamacpp-release.js --os win|linux --arch x64|arm64 [--gpu cuda|none] [--driver 572.16]
//
// --plain prints the same answer as tab-separated lines for a shell script:
//   tag<TAB>b13368 / note<TAB>text / file<TAB>name<TAB>url<TAB>sizeMB
//
// PRE_LLAMACPP_RELEASES_URL points it at a mirror of the release list (same
// JSON as GitHub's /repos/ggml-org/llama.cpp/releases) for machines that
// cannot reach GitHub.
//
// Two things about llama.cpp's releases that this hides from the installers:
//   - The "latest" release no longer carries the binaries. It carries a
//     nightly-tag.txt naming the build release that does.
//   - A CUDA build needs a second package, the CUDA runtime libraries, which
//     an NVIDIA driver does not include. The two must be the same CUDA version,
//     and the driver must be new enough for that version.

const http = require('http');
const https = require('https');

const API = (process.env.PRE_LLAMACPP_RELEASES_URL || 'https://api.github.com/repos/ggml-org/llama.cpp/releases').replace(/\/+$/, '');
const POINTER = 'nightly-tag.txt';

// The oldest NVIDIA driver branch that runs each CUDA version (NVIDIA's CUDA
// release notes). A version missing here is taken to need a newer driver than
// any listed, so it is only chosen when nothing known fits.
const CUDA_MIN_DRIVER = {
  '12.0': 525, '12.1': 530, '12.2': 535, '12.3': 545, '12.4': 550,
  '12.5': 555, '12.6': 560, '12.8': 570, '12.9': 575, '13.0': 580,
};

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) continue;
    const eq = a.indexOf('=');
    if (eq > 0) { out[a.slice(2, eq)] = a.slice(eq + 1); continue; }
    const next = argv[i + 1];
    if (next === undefined || next.startsWith('--')) { out[a.slice(2)] = true; continue; }
    out[a.slice(2)] = next;
    i++;
  }
  return out;
}

function get(url, { timeoutMs = 30000, redirects = 5 } = {}) {
  return new Promise((resolve, reject) => {
    const lib = url.startsWith('http:') ? http : https;
    const req = lib.get(url, { headers: { 'User-Agent': 'pre-installer', Accept: 'application/vnd.github+json, */*' }, timeout: timeoutMs }, (res) => {
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location && redirects > 0) {
        res.resume();
        resolve(get(new URL(res.headers.location, url).toString(), { timeoutMs, redirects: redirects - 1 }));
        return;
      }
      let body = '';
      res.setEncoding('utf-8');
      res.on('data', (c) => { body += c; if (body.length > 8 * 1024 * 1024) req.destroy(new Error('response too large')); });
      res.on('end', () => {
        if (res.statusCode !== 200) reject(new Error(`HTTP ${res.statusCode} from ${new URL(url).hostname}`));
        else resolve(body);
      });
    });
    req.on('timeout', () => req.destroy(new Error('timed out')));
    req.on('error', reject);
  });
}

const compareVersions = (a, b) => {
  const pa = String(a).split('.').map(Number);
  const pb = String(b).split('.').map(Number);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const d = (pa[i] || 0) - (pb[i] || 0);
    if (d) return d;
  }
  return 0;
};

/** Does this release hold builds for the system asked about? */
function hasBuilds(release, os) {
  const marker = os === 'win' ? '-bin-win-' : '-bin-ubuntu-';
  return !!release && Array.isArray(release.assets) && release.assets.some(a => a.name.startsWith('llama-') && a.name.includes(marker));
}

/**
 * Choose the files for one machine from a release's assets.
 * @param {object} release  GitHub release object ({ tag_name, assets: [{ name, browser_download_url, size }] })
 * @param {{ os: 'win'|'linux', arch: 'x64'|'arm64', gpu?: 'cuda'|'none', driver?: string }} want
 * @returns {{ tag: string, files: Array<{name: string, url: string, sizeMB: number}>, note: string }}
 */
function pick(release, want) {
  const tag = (release && release.tag_name) || '';
  const assets = (release && release.assets) || [];
  const ext = want.os === 'win' ? 'zip' : 'tar.gz';
  const sys = want.os === 'win' ? 'win' : 'ubuntu';
  const arch = want.arch === 'arm64' ? 'arm64' : 'x64';
  const file = (a) => ({ name: a.name, url: a.browser_download_url, sizeMB: Math.round((a.size || 0) / (1024 * 1024)) });
  const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  let note = '';

  if (want.gpu === 'cuda') {
    const re = new RegExp(`^llama-.*-bin-${sys}-cuda-(\\d+(?:\\.\\d+)*)-${arch}\\.${esc(ext)}$`);
    const builds = assets.map(a => ({ a, m: a.name.match(re) })).filter(x => x.m)
      .map(x => ({ asset: x.a, cuda: x.m[1] }))
      .sort((x, y) => compareVersions(x.cuda, y.cuda));
    if (builds.length) {
      const driverMajor = parseInt(String(want.driver || '').split('.')[0], 10);
      const minDriver = (cuda) => CUDA_MIN_DRIVER[cuda.split('.').slice(0, 2).join('.')] || Infinity;
      let chosen = null;
      if (driverMajor > 0) {
        // The newest CUDA build this driver is known to run
        const fits = builds.filter(b => minDriver(b.cuda) <= driverMajor);
        chosen = fits[fits.length - 1] || null;
        if (!chosen) {
          const known = builds.filter(b => Number.isFinite(minDriver(b.cuda)));
          if (known.length) {
            note = `The NVIDIA driver (${want.driver}) is older than the GPU build of llama.cpp needs (${minDriver(known[0].cuda)} or later for CUDA ${known[0].cuda}).`;
          } else {
            chosen = builds[0];   // nothing known about any of them: try the oldest
          }
        }
      } else {
        chosen = builds[0];       // driver unknown: the oldest CUDA runs on the most drivers
      }
      if (chosen) {
        const rt = new RegExp(`^cudart-.*-bin-${sys}-cuda-${esc(chosen.cuda)}-${arch}\\.${esc(ext)}$`);
        const runtime = assets.find(a => rt.test(a.name));
        const files = [file(chosen.asset)];
        if (runtime) files.push(file(runtime));
        else note = `No CUDA ${chosen.cuda} runtime package was published with this build; the GPU is used only if the CUDA ${chosen.cuda.split('.')[0]} libraries are already installed.`;
        return { tag, files, note };
      }
    } else {
      note = `This llama.cpp release has no CUDA build for ${sys} ${arch}.`;
    }
    if (note) return { tag, files: [], note };
  }

  const cpuNames = want.os === 'win'
    ? [new RegExp(`^llama-.*-bin-win-cpu-${arch}\\.zip$`), new RegExp(`^llama-.*-bin-win-avx2-${arch}\\.zip$`)]
    : [new RegExp(`^llama-.*-bin-ubuntu-${arch}\\.tar\\.gz$`)];
  for (const re of cpuNames) {
    const a = assets.find(x => re.test(x.name));
    if (a) return { tag, files: [file(a)], note };
  }
  return { tag, files: [], note: note || `This llama.cpp release has no build for ${sys} ${arch}.` };
}

/** Find the release that carries binaries for this system. */
async function findRelease(os, fetchText = get) {
  const latest = JSON.parse(await fetchText(`${API}/latest`));
  if (hasBuilds(latest, os)) return latest;

  const pointer = (latest.assets || []).find(a => a.name === POINTER);
  if (pointer) {
    const tag = (await fetchText(pointer.browser_download_url)).trim();
    if (/^[A-Za-z0-9._-]+$/.test(tag)) {
      const build = JSON.parse(await fetchText(`${API}/tags/${tag}`));
      if (hasBuilds(build, os)) return build;
    }
  }

  // Last resort: the newest of the recent releases that has builds
  const recent = JSON.parse(await fetchText(`${API}?per_page=10`));
  return (Array.isArray(recent) ? recent : []).find(r => hasBuilds(r, os)) || null;
}

async function main(argv = process.argv.slice(2)) {
  const args = parseArgs(argv);
  const os = args.os === 'win' || args.os === 'windows' ? 'win' : args.os === 'linux' ? 'linux' : '';
  if (!os) {
    process.stderr.write('Usage: node llamacpp-release.js --os win|linux --arch x64|arm64 [--gpu cuda|none] [--driver VERSION] [--plain]\n');
    return 2;
  }
  const want = { os, arch: args.arch === 'arm64' || args.arch === 'aarch64' ? 'arm64' : 'x64', gpu: args.gpu === 'cuda' ? 'cuda' : 'none', driver: typeof args.driver === 'string' ? args.driver : '' };
  let result;
  try {
    const release = await findRelease(os);
    result = release ? pick(release, want) : { tag: '', files: [], note: 'No llama.cpp release with builds for this system was found.' };
  } catch (err) {
    result = { tag: '', files: [], note: `The llama.cpp release list could not be read: ${err.message}` };
  }
  if (args.plain) {
    const clean = (v) => String(v).replace(/[\t\r\n]+/g, ' ');
    const lines = [`tag\t${clean(result.tag)}`];
    if (result.note) lines.push(`note\t${clean(result.note)}`);
    for (const f of result.files) lines.push(`file\t${clean(f.name)}\t${clean(f.url)}\t${f.sizeMB}`);
    process.stdout.write(lines.join('\n') + '\n');
  } else {
    process.stdout.write(JSON.stringify(result) + '\n');
  }
  return 0;
}

module.exports = { main, pick, findRelease, hasBuilds, compareVersions, parseArgs, CUDA_MIN_DRIVER };

if (require.main === module) {
  main().then((code) => { process.exitCode = code; });
}
