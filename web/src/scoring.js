// PRE Web GUI — shared confidence scoring.
//
// Both the calibration profile (per tool-category) and the skills effectiveness
// tracker (per custom tool) score outcomes with the same formula:
//
//     score = successes / (observations + 2 * corrections)   clamped to [0, 1]
//
// returning null below a minimum number of observations (so a couple of lucky
// or unlucky runs don't produce a confident-looking number). This module is the
// single source of truth for that math so the two trackers can't drift apart.

/**
 * @param {object} o
 * @param {number} o.successes      successful outcomes
 * @param {number} o.observations   total observations (calibration: `total`; skills: `uses`)
 * @param {number} o.corrections    user corrections (penalized 2x)
 * @param {number} o.minObservations gate below which we return null (default 1)
 * @returns {number|null} score in [0,1], or null when under the gate
 */
function confidenceScore({ successes = 0, observations = 0, corrections = 0, minObservations = 1 }) {
  if (observations < minObservations) return null;
  const effectiveTotal = observations + corrections * 2;
  if (effectiveTotal <= 0) return null;
  return Math.max(0, Math.min(1, successes / effectiveTotal));
}

module.exports = { confidenceScore };
