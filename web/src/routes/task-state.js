// Live task-state (plan + constraints) API for the plan panel.
// The model owns the plan via the task_state tool; this lets the USER read and
// edit it — check items off, add/remove/reorder steps & constraints — and the
// harness re-injects the updated version into the model's context each turn.
// Every write goes through the task-state module's save(), which broadcasts a
// `task_state` WS event so the panel updates live.

const { Router } = require('express');
const taskState = require('../task-state');

const router = Router();

// GET /api/task-state?session=web:general  → { enabled, session, state }
router.get('/task-state', (req, res) => {
  const session = req.query.session;
  if (!session) return res.status(400).json({ error: 'session is required' });
  res.json({ enabled: taskState.enabled(), session, state: taskState.load(session) });
});

// POST /api/task-state  { session, task, steps[], constraints[] }
router.post('/task-state', (req, res) => {
  const { session, task, steps, constraints } = req.body || {};
  if (!session) return res.status(400).json({ error: 'session is required' });
  const state = taskState.setPlan(session, { task, plan: steps, constraints });
  res.json({ success: true, state });
});

// DELETE /api/task-state?session=web:general
router.delete('/task-state', (req, res) => {
  const session = req.query.session;
  if (!session) return res.status(400).json({ error: 'session is required' });
  taskState.clear(session);
  res.json({ success: true });
});

module.exports = router;
