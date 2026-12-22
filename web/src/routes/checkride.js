// PRE Web GUI — Checkride routes.
//
// Thin glue over src/checkride.js for the Checkride panel: what the model is
// rated for, the squawk list, starting and stopping a run, and the settings.

const { Router } = require('express');
const checkride = require('../checkride');

const router = Router();

function fail(res, err) {
  const status = err && err.status ? err.status : 500;
  res.status(status).json({ error: (err && err.message) || 'Checkride failed' });
}

// GET /api/checkride → everything the panel shows
router.get('/checkride', (_req, res) => {
  try { res.json(checkride.overview()); } catch (err) { fail(res, err); }
});

// GET /api/checkride/summary → the rating, squawk count and any unread logbook entry
router.get('/checkride/summary', (_req, res) => {
  try { res.json(checkride.summary()); } catch (err) { fail(res, err); }
});

// GET /api/checkride/status → progress of the run under way
router.get('/checkride/status', (_req, res) => {
  res.json(checkride.status());
});

// GET /api/checkride/models → models a run can be pointed at without loading anything
router.get('/checkride/models', async (_req, res) => {
  try { res.json({ models: await checkride.candidates() }); } catch (err) { fail(res, err); }
});

// GET /api/checkride/kind/:kind?model=key → the cases of one kind of work
router.get('/checkride/kind/:kind', (req, res) => {
  try { res.json({ kind: req.params.kind, cases: checkride.kindDetails(req.params.kind, req.query.model || null) }); }
  catch (err) { fail(res, err); }
});

// POST /api/checkride/build → read history again
router.post('/checkride/build', async (_req, res) => {
  try { res.json({ success: true, cases: await checkride.build() }); } catch (err) { fail(res, err); }
});

// POST /api/checkride/run { mode: quick|full|squawks, model? }
router.post('/checkride/run', async (req, res) => {
  const { mode, model } = req.body || {};
  try { res.json({ success: true, ...(await checkride.start({ mode: mode || 'quick', model: model || null })) }); }
  catch (err) { fail(res, err); }
});

// POST /api/checkride/stop
router.post('/checkride/stop', (_req, res) => {
  res.json({ success: true, stopped: checkride.stop() });
});

// POST /api/checkride/config { …settings to change }
router.post('/checkride/config', (req, res) => {
  try { res.json({ success: true, config: checkride.setConfig(req.body || {}) }); } catch (err) { fail(res, err); }
});

// POST /api/checkride/squawks { session, match?, request?, note?, step? } → flag a reply
// step: the step PRE took was the mistake (it is then tested not to come back)
router.post('/checkride/squawks', async (req, res) => {
  const { session, match, request, note, step } = req.body || {};
  try { res.json({ success: true, squawk: await checkride.flagSquawk({ session, match, request, note, step: step === true }) }); }
  catch (err) { fail(res, err); }
});

// DELETE /api/checkride/squawks/:id → take a squawk off the list
router.delete('/checkride/squawks/:id', (req, res) => {
  try { res.json({ success: checkride.dismissSquawk(req.params.id) }); } catch (err) { fail(res, err); }
});

// POST /api/checkride/logbook/seen → the morning card was read
router.post('/checkride/logbook/seen', (_req, res) => {
  try { res.json({ success: checkride.markLogbookSeen() }); } catch (err) { fail(res, err); }
});

module.exports = router;
