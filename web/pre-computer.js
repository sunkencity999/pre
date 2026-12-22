#!/usr/bin/env node
// pre-computer — operate desktop apps from a terminal (macOS, Windows, Linux).
// Also the bridge the PRE CLI uses for its `computer` tool (--bridge).
// See src/tools/computer-bridge.js.

require('./src/tools/computer-bridge').main().then(
  (code) => { process.exitCode = code; if (process.argv.includes('--bridge')) process.exit(code); },
  (err) => { process.stderr.write(`pre-computer: ${err && err.message ? err.message : err}\n`); process.exit(1); },
);
