/**
 * llamacpp-release.js: which llama.cpp files the Windows and Linux installers
 * download for a machine. Checked against a saved copy of the real release
 * list (test/fixtures/llamacpp-releases.json), and once end to end as a child
 * process reading a local stand-in for the release list.
 */
const fs = require('fs');
const path = require('path');
const http = require('http');
const { spawn } = require('child_process');

const rel = require('../llamacpp-release');
const SCRIPT = path.join(__dirname, '..', 'llamacpp-release.js');
const fixture = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'llamacpp-releases.json'), 'utf-8'));
const { latest, build } = fixture;

const names = (result) => result.files.map(f => f.name);

describe('choosing the files for a machine', () => {
  test('Windows without an NVIDIA card: the CPU build', () => {
    const r = rel.pick(build, { os: 'win', arch: 'x64', gpu: 'none' });
    expect(r.tag).toBe('b13368');
    expect(names(r)).toEqual(['llama-b13368-bin-win-cpu-x64.zip']);
    expect(r.files[0].url).toMatch(/^https:\/\/github\.com\/ggml-org\/llama\.cpp\/releases\/download\/b13368\//);
    expect(r.files[0].sizeMB).toBeGreaterThan(5);
    expect(r.note).toBe('');
  });

  test('Windows with an NVIDIA card: the CUDA build and its runtime package, same CUDA version', () => {
    const r = rel.pick(build, { os: 'win', arch: 'x64', gpu: 'cuda', driver: '560.94' });
    expect(names(r)).toEqual(['llama-b13368-bin-win-cuda-12.4-x64.zip', 'cudart-llama-bin-win-cuda-12.4-x64.zip']);
    expect(r.note).toBe('');
  });

  test('a driver too old for any known CUDA build: no files, and the reason', () => {
    const r = rel.pick(build, { os: 'win', arch: 'x64', gpu: 'cuda', driver: '537.13' });
    expect(r.files).toEqual([]);
    expect(r.note).toMatch(/537\.13/);
    expect(r.note).toMatch(/550 or later for CUDA 12\.4/);
  });

  test('driver version unknown: the oldest CUDA build, which the most drivers run', () => {
    const r = rel.pick(build, { os: 'win', arch: 'x64', gpu: 'cuda' });
    expect(names(r)[0]).toBe('llama-b13368-bin-win-cuda-12.4-x64.zip');
  });

  test('Linux: CPU builds for x64 and arm64', () => {
    expect(names(rel.pick(build, { os: 'linux', arch: 'x64', gpu: 'none' }))).toEqual(['llama-b13368-bin-ubuntu-x64.tar.gz']);
    expect(names(rel.pick(build, { os: 'linux', arch: 'arm64', gpu: 'none' }))).toEqual(['llama-b13368-bin-ubuntu-arm64.tar.gz']);
  });

  test('Linux with an NVIDIA card: the newest CUDA build the driver is known to run', () => {
    const r = rel.pick(build, { os: 'linux', arch: 'x64', gpu: 'cuda', driver: '570.86' });
    expect(names(r)).toEqual(['llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz', 'cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz']);
    const old = rel.pick(build, { os: 'linux', arch: 'x64', gpu: 'cuda', driver: '550.120' });
    expect(old.files).toEqual([]);
    expect(old.note).toMatch(/570 or later for CUDA 12\.8/);
  });

  test('only a CUDA version this file knows nothing about: it is tried, not refused', () => {
    const r = rel.pick(build, { os: 'linux', arch: 'arm64', gpu: 'cuda', driver: '570.86' });
    expect(names(r)).toEqual(['llama-b13368-bin-ubuntu-cuda-13.5-arm64.tar.gz', 'cudart-llama-b13368-bin-ubuntu-cuda-13.5-arm64.tar.gz']);
  });

  test('a release with nothing for this system says so', () => {
    const r = rel.pick({ tag_name: 'b1', assets: [{ name: 'llama-b1-bin-macos-arm64.tar.gz', browser_download_url: 'x', size: 1 }] }, { os: 'win', arch: 'x64', gpu: 'none' });
    expect(r.files).toEqual([]);
    expect(r.note).toMatch(/no build for win x64/);
  });

  test('a CUDA build published without its runtime package is still offered, with a note', () => {
    const assets = build.assets.filter(a => !a.name.startsWith('cudart-'));
    const r = rel.pick({ tag_name: 'b13368', assets }, { os: 'win', arch: 'x64', gpu: 'cuda', driver: '560.94' });
    expect(names(r)).toEqual(['llama-b13368-bin-win-cuda-12.4-x64.zip']);
    expect(r.note).toMatch(/No CUDA 12\.4 runtime package/);
  });

  test('version numbers compare by number, not by text', () => {
    expect(rel.compareVersions('12.10', '12.9')).toBeGreaterThan(0);
    expect(rel.compareVersions('12.4', '12.4.0')).toBe(0);
    expect(rel.compareVersions('13.0', '12.8')).toBeGreaterThan(0);
  });
});

describe('finding the release that carries the builds', () => {
  const fakeFetch = (pages) => {
    const asked = [];
    const fetchText = async (url) => {
      asked.push(url);
      const hit = Object.keys(pages).find(k => url.endsWith(k));
      if (!hit) throw new Error(`HTTP 404 from test (${url})`);
      return typeof pages[hit] === 'string' ? pages[hit] : JSON.stringify(pages[hit]);
    };
    return { fetchText, asked };
  };

  test('"latest" holds only a pointer file: the build release it names is used', async () => {
    const { fetchText, asked } = fakeFetch({ '/latest': latest, 'nightly-tag.txt': 'b13368\n', '/tags/b13368': build });
    const found = await rel.findRelease('win', fetchText);
    expect(found.tag_name).toBe('b13368');
    expect(asked).toHaveLength(3);
    expect(asked[2]).toMatch(/\/releases\/tags\/b13368$/);
  });

  test('"latest" already holds the builds: nothing else is fetched', async () => {
    const { fetchText, asked } = fakeFetch({ '/latest': build });
    const found = await rel.findRelease('linux', fetchText);
    expect(found.tag_name).toBe('b13368');
    expect(asked).toHaveLength(1);
  });

  test('no usable pointer: the newest recent release with builds', async () => {
    const { fetchText } = fakeFetch({ '/latest': { tag_name: 'v2', assets: [] }, '?per_page=10': [{ tag_name: 'v2', assets: [] }, build] });
    expect((await rel.findRelease('win', fetchText)).tag_name).toBe('b13368');
  });

  test('a pointer that is not a plain tag name is not followed', async () => {
    const { fetchText, asked } = fakeFetch({ '/latest': latest, 'nightly-tag.txt': '../../other/repo', '?per_page=10': [] });
    expect(await rel.findRelease('win', fetchText)).toBeNull();
    expect(asked.some(u => u.includes('other/repo'))).toBe(false);
  });
});

describe('as the installers run it', () => {
  let server;
  let base;

  beforeAll((done) => {
    server = http.createServer((req, res) => {
      const u = req.url.split('?')[0];
      res.setHeader('Content-Type', 'application/json');
      if (u === '/releases/latest') {
        // The pointer file's address, served from this stand-in
        const copy = JSON.parse(JSON.stringify(latest));
        copy.assets[0].browser_download_url = `${base}/files/nightly-tag.txt`;
        return res.end(JSON.stringify(copy));
      }
      if (u === '/files/nightly-tag.txt') return res.end('b13368\n');
      if (u === '/releases/tags/b13368') return res.end(JSON.stringify(build));
      res.statusCode = 404;
      res.end('{}');
    });
    server.listen(0, '127.0.0.1', () => { base = `http://127.0.0.1:${server.address().port}`; done(); });
  });
  afterAll((done) => { server.close(done); });

  const run = (args, env = {}) => new Promise((resolve) => {
    const child = spawn(process.execPath, [SCRIPT, ...args], { env: { ...process.env, ...env } });
    let out = '';
    let err = '';
    child.stdout.on('data', (c) => { out += c; });
    child.stderr.on('data', (c) => { err += c; });
    child.on('close', (code) => resolve({ code, out, err }));
  });

  test('one JSON line by default', async () => {
    const r = await run(['--os', 'win', '--arch', 'x64', '--gpu', 'cuda', '--driver', '560.94'], { PRE_LLAMACPP_RELEASES_URL: `${base}/releases` });
    expect(r.code).toBe(0);
    const answer = JSON.parse(r.out.trim());
    expect(answer.tag).toBe('b13368');
    expect(answer.files.map(f => f.name)).toEqual(['llama-b13368-bin-win-cuda-12.4-x64.zip', 'cudart-llama-bin-win-cuda-12.4-x64.zip']);
  });

  test('--plain: tab-separated lines for a shell script', async () => {
    const r = await run(['--os', 'linux', '--arch', 'aarch64', '--plain'], { PRE_LLAMACPP_RELEASES_URL: `${base}/releases/` });
    expect(r.code).toBe(0);
    const lines = r.out.trim().split('\n').map(l => l.split('\t'));
    expect(lines[0]).toEqual(['tag', 'b13368']);
    expect(lines[1][0]).toBe('file');
    expect(lines[1][1]).toBe('llama-b13368-bin-ubuntu-arm64.tar.gz');
    expect(lines[1][2]).toMatch(/^https:\/\//);
    expect(Number(lines[1][3])).toBeGreaterThan(0);
  });

  test('a release list that cannot be read is an answer with a note, not a crash', async () => {
    const r = await run(['--os', 'win', '--arch', 'x64'], { PRE_LLAMACPP_RELEASES_URL: 'http://127.0.0.1:9/releases' });
    expect(r.code).toBe(0);
    const answer = JSON.parse(r.out.trim());
    expect(answer.files).toEqual([]);
    expect(answer.note).toMatch(/could not be read/);
  });

  test('without --os: usage, exit code 2', async () => {
    const r = await run([]);
    expect(r.code).toBe(2);
    expect(r.err).toMatch(/Usage:/);
  });
});
