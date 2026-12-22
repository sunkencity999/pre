#!/usr/bin/env node
// pre-host-bridge — lets a PRE that runs in a container (a holon deck, for
// one) see and operate this computer's desktop. Run it on the computer whose
// desktop is meant, in your own session.   pre-host-bridge --help
//
// Node built-ins only: it runs from a bare checkout, without `npm install`.
require('./src/host-bridge-cli').main().then(
  (code) => { process.exitCode = code; },
  (err) => { process.stderr.write(`pre-host-bridge: ${err && err.message ? err.message : err}\n`); process.exitCode = 1; },
);
