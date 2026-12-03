// Run with: cd harness && npm test
//
// The kill schedule's arithmetic and the slow model, which are what the
// experiments' numbers rest on. The schedule itself, and the browser, are
// exercised by running an experiment.
import assert from "node:assert/strict";
import { mock, test } from "node:test";

import { killProbability, REPLACE_AFTER_MS, type Slot, slowMsFor, slowTabCount, startChaos } from "./run";
import type { Tab } from "./tabs";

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

// The schedule itself, on a fake clock. A kill rate of 6 per minute means a
// whole pool dies every tick, and 0 means none of it does, so neither case
// needs a stubbed random number.
test("every tick kills the pool and a replacement follows five seconds later", async () => {
  mock.timers.enable({ apis: ["setInterval", "setTimeout"] });
  try {
    const closed: string[] = [];
    let opened = 0;
    const tab = (label: string): Tab => ({ label, slowMs: 0, close: async () => void closed.push(label) });
    const open = async (): Promise<Tab> => tab(`replacement-${++opened}`);
    const slots: Slot[] = [
      { slowMs: 0, tab: tab("tab-1"), replacing: null },
      { slowMs: 60, tab: tab("tab-2"), replacing: null },
    ];

    const chaos = startChaos(open, slots, 6);
    mock.timers.tick(10_000);
    assert.equal(chaos.deaths(), 2, "both tabs should have died");
    assert.deepEqual(closed, ["tab-1", "tab-2"]);
    assert.deepEqual(
      slots.map((s) => s.tab),
      [null, null],
      "a dead slot holds no tab until its replacement opens",
    );

    mock.timers.tick(REPLACE_AFTER_MS);
    await Promise.resolve(); // let the open() promises settle
    assert.equal(opened, 2, "each dead slot should have opened a replacement");
    assert.deepEqual(
      slots.map((s) => s.slowMs),
      [0, 60],
      "a replacement inherits its slot's speed",
    );
    await chaos.stop();
  } finally {
    mock.timers.reset();
  }
});

test("a kill rate of zero never kills anything", async () => {
  mock.timers.enable({ apis: ["setInterval", "setTimeout"] });
  try {
    const slots: Slot[] = [{ slowMs: 0, tab: { label: "tab-1", slowMs: 0, close: async () => {} }, replacing: null }];
    const chaos = startChaos(async () => ({ label: "nope", slowMs: 0, close: async () => {} }), slots, 0);
    for (let i = 0; i < 10; i++) mock.timers.tick(10_000);
    assert.equal(chaos.deaths(), 0);
    assert.equal(slots[0].tab?.label, "tab-1");
    await chaos.stop();
  } finally {
    mock.timers.reset();
  }
});
