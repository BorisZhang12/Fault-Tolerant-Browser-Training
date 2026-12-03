// Chaos harness: the kill schedule and the slow model, which are what the
// experiments' numbers rest on.
//
// The design's kill rate is per minute: every 10 s each live tab is closed with
// probability p/6, so about p of the pool dies per minute, and a replacement
// opens 5 s later. A fraction of the tabs can be slowed to imitate a weak
// device.

/** How often the kill schedule fires. The design's kill rate is per minute. */
const KILL_TICK_MS = 10_000;
/** A killed tab's replacement opens this long after it died. */
const REPLACE_AFTER_MS = 5_000;
/**
 * A slowed tab's delay is a multiple of one training step.
 *
 * shortcut: one step is taken as 30 ms, measured on the development machine
 * rather than per tab, so slowFactor is approximate; measure a tab's first
 * shard and derive its delay from that if E5 needs the factor to be exact.
 */
const STEP_MS = 30;
/** A single run's budget. Five epochs of twenty tabs is the slowest case. */
const RUN_TIMEOUT_MS = 45 * 60_000;

/** The chance one tab dies in one tick, from a rate given per minute. */
export function killProbability(ratePerMinute: number): number {
  return (ratePerMinute * KILL_TICK_MS) / 60_000;
}

/** The per-step delay that makes a tab slowFactor times slower. */
export function slowMsFor(slowFactor: number): number {
  return Math.round((slowFactor - 1) * STEP_MS);
}

/** How many of a pool's tabs are slowed. */
export function slowTabCount(tabs: number, slowFraction: number): number {
  return Math.round(tabs * slowFraction);
}
