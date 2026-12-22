// Tests for the slot-based inference queue — especially the idempotent-release
// invariant. A double release used to free a slot AND hand it to the next waiter
// twice, corrupting GPU serialization under contention (two holders, one slot).

const { slotManager } = require('../src/inference-queue');

describe('inference-queue — release idempotency', () => {
  test('double release resolves exactly one waiter, never double-allocates', async () => {
    const n = slotManager.numSlots;

    // Fill every slot.
    const held = [];
    for (let i = 0; i < n; i++) held.push(await slotManager.acquireSlot('user'));

    // Queue two waiters (both pending — all slots are taken).
    let w1 = 0, w2 = 0;
    const p1 = slotManager.acquireSlot('user').then(h => { w1++; return h; });
    const p2 = slotManager.acquireSlot('user').then(h => { w2++; return h; });

    // Release the same handle twice. The second call must be a no-op — otherwise
    // it would free the slot the first waiter just took and hand it to the second.
    held[0].release();
    held[0].release();

    // Let the first waiter's .then run.
    const h1 = await p1;

    expect(w1).toBe(1);          // exactly one waiter served by the single real release
    expect(w2).toBe(0);          // the second waiter is still queued, not double-served

    // No slot is free and no holder is duplicated.
    const status = slotManager.getStatus();
    expect(status.slots.filter(s => s === 'free')).toHaveLength(0);
    const holders = status.slots.filter(s => s !== 'free');
    expect(new Set(holders).size).toBe(holders.length); // all unique

    // Clean up: release everything so the singleton is left idle for other files.
    h1.release();
    const h2 = await p2;
    h2.release();
    for (let i = 1; i < n; i++) held[i].release();
  });

  test('releasing an already-idle handle does not corrupt free slots', async () => {
    const h = await slotManager.acquireSlot('user');
    h.release();
    h.release(); // no-op
    const status = slotManager.getStatus();
    // Every slot should be free and there should be exactly numSlots of them.
    expect(status.slots.filter(s => s === 'free')).toHaveLength(slotManager.numSlots);
    expect(status.queueLength).toBe(0);
  });
});
