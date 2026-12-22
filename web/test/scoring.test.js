// Tests for the shared confidence-scoring util (scoring.js)

const { confidenceScore } = require('../src/scoring');

describe('scoring — confidenceScore', () => {
  test('returns null below the observation gate', () => {
    expect(confidenceScore({ successes: 2, observations: 2, corrections: 0, minObservations: 3 })).toBeNull();
    expect(confidenceScore({ successes: 4, observations: 4, corrections: 0, minObservations: 5 })).toBeNull();
  });

  test('perfect record scores 1.0 at the gate', () => {
    expect(confidenceScore({ successes: 3, observations: 3, corrections: 0, minObservations: 3 })).toBe(1);
    expect(confidenceScore({ successes: 5, observations: 5, corrections: 0, minObservations: 5 })).toBe(1);
  });

  test('corrections are penalized 2x', () => {
    // 2 successes, 3 observations, 1 correction → 2 / (3 + 2) = 0.4
    expect(confidenceScore({ successes: 2, observations: 3, corrections: 1, minObservations: 3 })).toBeCloseTo(0.4, 5);
  });

  test('clamps to [0,1] and never divides by zero', () => {
    expect(confidenceScore({ successes: 99, observations: 5, corrections: 0, minObservations: 5 })).toBe(1);
    expect(confidenceScore({ successes: 0, observations: 5, corrections: 0, minObservations: 5 })).toBe(0);
  });

  test('matches the legacy calibration formula (min 5)', () => {
    // legacy: successes / (total + 2*corrections), clamped, null if total<5
    const legacy = (s, t, c) => (t < 5 ? null : Math.max(0, Math.min(1, s / (t + c * 2))));
    for (const [s, t, c] of [[4, 4, 0], [5, 5, 0], [3, 6, 1], [7, 10, 2]]) {
      expect(confidenceScore({ successes: s, observations: t, corrections: c, minObservations: 5 }))
        .toBe(legacy(s, t, c));
    }
  });

  test('matches the legacy skills formula (min 3)', () => {
    const legacy = (s, u, c) => (u < 3 ? null : Math.max(0, Math.min(1, s / ((u + c * 2) || 1))));
    for (const [s, u, c] of [[2, 2, 0], [3, 3, 0], [2, 3, 1], [1, 5, 4]]) {
      expect(confidenceScore({ successes: s, observations: u, corrections: c, minObservations: 3 }))
        .toBe(legacy(s, u, c));
    }
  });
});
