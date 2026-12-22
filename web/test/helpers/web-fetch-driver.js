// Runs web_fetch in a plain Node process and prints what it returned.
//
// Why a separate process: Jest's module loader cannot load stealth-siphon
// (its HTML-to-Markdown dependencies are ES modules that Node itself can
// `require`, but Jest cannot). test/web-fetch-reader.test.js starts this
// with HOME pointing at a scratch folder and a list of steps to run.
//
//   node web-fetch-driver.js <steps.json>
//
// Steps, in order (each adds one entry to the result list):
//   { "fetch": { "url": "...", ... } }        -> the text web_fetch returned
//   { "fetchAll": { "url": "...", ... } }     -> every part of a long document, in order
//   { "settings": { ... } | null }            -> write / remove ~/.pre/web.json
//   { "env": { "NAME": "value" | null } }     -> set / unset environment variables
//   { "call": "status" | "summary" | "canRender" }
//   { "httpGet": ["url", { headers }] }       -> { status, finalUrl, body }

const fs = require('fs');
const path = require('path');
const reader = require('../../src/tools/web-reader');
const web = require('../../src/tools/web');

async function runStep(step) {
  if (step.fetch) return web.webFetch(step.fetch);
  if (step.fetchAll) {
    // Read a long document the way a model would: follow each "offset=" to the next part
    const parts = [];
    let args = { ...step.fetchAll };
    for (let i = 0; i < 50; i++) {
      const out = await web.webFetch(args);
      parts.push(out);
      const more = out.match(/offset=(\d+)\]$/);
      if (!more) break;
      args = { ...step.fetchAll, offset: Number(more[1]) };
    }
    return parts;
  }
  if ('settings' in step) {
    const file = reader.settingsFile();
    fs.mkdirSync(path.dirname(file), { recursive: true });
    if (step.settings) fs.writeFileSync(file, JSON.stringify(step.settings));
    else if (fs.existsSync(file)) fs.unlinkSync(file);
    reader._reset();
    return null;
  }
  if (step.env) {
    for (const [name, value] of Object.entries(step.env)) {
      if (value === null) delete process.env[name]; else process.env[name] = String(value);
    }
    reader._reset();
    return null;
  }
  if (step.call === 'status') return reader.status();
  if (step.call === 'summary') return reader.summary();
  if (step.call === 'canRender') return reader.canRender();
  if (step.httpGet) {
    const r = await web._httpGet(...step.httpGet);
    return { status: r.statusCode, finalUrl: r.finalUrl, body: r.data.toString('utf-8') };
  }
  throw new Error(`unknown step: ${JSON.stringify(step)}`);
}

(async () => {
  const steps = JSON.parse(fs.readFileSync(process.argv[2], 'utf-8'));
  const results = [];
  for (const step of steps) results.push(await runStep(step));
  await reader.shutdown();
  process.stdout.write('\n@@RESULT@@' + JSON.stringify(results), () => process.exit(0));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
