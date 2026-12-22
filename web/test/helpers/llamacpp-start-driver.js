// Child-process driver for test/context-window.test.js.
//
// PRE starts llama-server itself. Once that server is up, the context window
// PRE reports must be the one the server says it has, not the configured size.
// Here a stand-in llama-server answers /health and /props with a window of
// 2,048 tokens while the provider setting says 8,192.
//
// It runs as a child process, with the home folder pointing at a scratch
// directory, because llamacpp.js writes its log into ~/.pre.
//
// Prints one JSON line: { started, before, after }.
const fs = require('fs');
const os = require('os');
const path = require('path');
const net = require('net');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function freePort() {
  return new Promise((resolve, reject) => {
    const s = net.createServer();
    s.on('error', reject);
    s.listen(0, '127.0.0.1', () => {
      const { port } = s.address();
      s.close(() => resolve(port));
    });
  });
}

const STAND_IN = `
const http = require('http');
const port = Number(process.argv[process.argv.indexOf('--port') + 1]);
http.createServer((req, res) => {
  res.writeHead(200, { 'Content-Type': 'application/json' });
  if (req.url === '/health') return res.end('{"status":"ok"}');
  if (req.url === '/props') return res.end(JSON.stringify({ default_generation_settings: { n_ctx: 2048 }, total_slots: 1 }));
  res.end('{}');
}).listen(port, '127.0.0.1');
process.on('SIGTERM', () => process.exit(0));
`;

(async () => {
  const home = os.homedir();
  const preDir = path.join(home, '.pre');
  fs.mkdirSync(preDir, { recursive: true });

  const port = await freePort();
  const model = path.join(home, 'model.gguf');
  fs.writeFileSync(model, 'GGUF');
  const interpreter = /\s/.test(process.execPath) ? '/usr/bin/env node' : process.execPath;
  const binary = path.join(home, 'llama-server');
  fs.writeFileSync(binary, `#!${interpreter}\n${STAND_IN}`, { mode: 0o755 });
  fs.writeFileSync(path.join(preDir, 'connections.json'), JSON.stringify({
    _provider: {
      active: 'llamacpp',
      llamacpp: { base_url: `http://127.0.0.1:${port}`, model_path: model, port, context_size: 8192 },
    },
  }));

  const cw = require('../../src/context-window');
  const llamacpp = require('../../src/llamacpp');
  const provider = require('../../src/connections').getProvider();

  await cw.refresh({ timeoutMs: 1500 }); // nothing is listening yet: the setting is all there is
  const before = cw.info();

  const result = await llamacpp.ensureStarted({ ...provider, binary_path: binary });

  // No lookup is asked for from here: info() only reports. The one that
  // arrives is the one the start itself triggered.
  let after = cw.info();
  for (let i = 0; i < 60 && after.source !== 'server'; i++) {
    await sleep(50);
    after = cw.info();
  }
  llamacpp.shutdown();
  console.log(JSON.stringify({ started: result.started, before, after }));
})().catch((err) => {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
