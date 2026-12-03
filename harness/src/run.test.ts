// Run with: cd harness && npm test
//
// The kill schedule's arithmetic and the slow model, which are what the
// experiments' numbers rest on. The schedule itself, and the browser, are
// exercised by running an experiment.
import assert from "node:assert/strict";
import { test } from "node:test";

import { killProbability, slowMsFor, slowTabCount } from "./run";

test("a kill rate per minute becomes a per-tick chance, the design's p/6", () => {
  // Six ticks to the minute, so a tab's chance per tick is a sixth of the rate.
  assert.ok(Math.abs(killProbability(0.3) - 0.05) < 1e-12);
  assert.ok(Math.abs(killProbability(0.5) - 0.5 / 6) < 1e-12);
  assert.equal(killProbability(0), 0, "no kill rate must never kill anything");
});

test("a slow factor becomes a per-step delay, and full speed means no delay", () => {
  assert.equal(slowMsFor(1), 0);
  assert.equal(slowMsFor(3), 60, "3x slower is two extra steps' worth of delay per step");
});

test("the slowed fraction of a pool is a whole number of tabs", () => {
  assert.equal(slowTabCount(10, 0.3), 3);
  assert.equal(slowTabCount(10, 0), 0);
  assert.equal(slowTabCount(1, 0.3), 0, "a single tab is not partly slow");
  assert.equal(slowTabCount(5, 1), 5);
});
