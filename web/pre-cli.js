#!/usr/bin/env node
// pre-cli — chat with PRE from a terminal (Linux, Windows, macOS).
// Connects to the PRE server (starting it if needed), so the agent has the
// same tools as the web GUI, including desktop control.
// See src/terminal-client.js.

require('./src/terminal-client').main().then(
  (code) => { process.exit(code); },
  (err) => { process.stderr.write(`pre-cli: ${err && err.message ? err.message : err}\n`); process.exit(1); },
);
