#!/usr/bin/env node
// pre-open - what PRE's app icon runs: open PRE, or switch to it.
//
//   pre-open                 the GUI: start the server if needed, then show the
//                            window (the one already open, if there is one)
//   pre-open terminal        the terminal chat, in a new terminal window
//   pre-open --browser       the GUI in the default browser instead of its own window
//   pre-open --plan          say what would be done, as JSON, and do nothing
//   pre-open --help
//
// Settings: PRE_WEB_PORT (7749), PRE_OPEN=browser, PRE_APP_BROWSER (a Chrome-family
// browser to use for the window), PRE_APP_BROWSER_ARGS, PRE_OPEN_WAIT_MS.
// Exit: 0 shown, 1 could not, 2 bad arguments.

'use strict';

const launcher = require('./src/app-launcher');

const HELP = `pre-open - open PRE, or switch to it

  pre-open [gui]        start PRE if needed and show its window
  pre-open terminal     open the terminal chat in a new terminal window
    --browser           use the default browser, not a window of its own
    --plan              print what would be done (JSON) and do nothing
    --quiet             no message box when something goes wrong
    --help
`;

async function main(argv) {
  const flags = new Set(argv.filter((a) => a.startsWith('--')));
  const words = argv.filter((a) => !a.startsWith('--'));
  const known = new Set(['--browser', '--plan', '--quiet', '--help']);
  const bad = [...flags].find((f) => !known.has(f));
  if (bad || words.length > 1 || (words[0] && !['gui', 'terminal'].includes(words[0]))) {
    process.stderr.write(`pre-open: unknown argument ${bad || words[words.length - 1]}\n\n${HELP}`);
    return 2;
  }
  if (flags.has('--help')) { process.stdout.write(HELP); return 0; }
  const mode = words[0] || 'gui';
  const browser = flags.has('--browser');

  if (flags.has('--plan')) {
    const plan = mode === 'terminal'
      ? { mode, terminal: launcher.terminalPlan() }
      : { mode, url: launcher.baseUrl(), server: launcher.serverCommand(), show: launcher.guiPlan({ browser }) };
    process.stdout.write(JSON.stringify(plan, null, 2) + '\n');
    return 0;
  }

  const result = mode === 'terminal' ? launcher.openTerminal() : await launcher.openGui({ browser });
  if (!result.ok) {
    process.stderr.write(`pre-open: ${result.error}\n`);
    if (!flags.has('--quiet')) launcher.showProblem(result.error);
    return 1;
  }
  if (mode === 'gui') {
    const how = { 'native-app': 'the PRE window app', 'app-window': 'its own window', browser: 'the default browser' }[result.how];
    process.stdout.write(`PRE ${result.switched ? 'was already open: switched to' : 'opened in'} ${how}${result.startedServer ? ' (server started)' : ''}.\n`);
  }
  return 0;
}

main(process.argv.slice(2)).then((code) => { process.exitCode = code; }, (err) => {
  process.stderr.write(`pre-open: ${err.message}\n`);
  process.exitCode = 1;
});
