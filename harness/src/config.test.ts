// Run with: cd harness && npm test
import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { expandRuns, parseConfig, readConfig, type ExperimentConfig } from "./config";

const base: ExperimentConfig = {
  id: "E9",
  question: "does it expand?",
  tabs: [1],
  killRates: [0],
  epochs: 5,
  seeds: 1,
  slowFraction: 0,
  slowFactor: 1,
};

test("expands every axis, seeds innermost", () => {
  const runs = expandRuns({ ...base, tabs: [1, 10], killRates: [0, 0.3], seeds: 2 });
  assert.equal(runs.length, 2 * 2 * 2);
  assert.deepEqual(
    runs.map((r) => r.runId),
    [
      "E9-1tabs-kill0-seed1",
      "E9-1tabs-kill0-seed2",
      "E9-1tabs-kill30-seed1",
      "E9-1tabs-kill30-seed2",
      "E9-10tabs-kill0-seed1",
      "E9-10tabs-kill0-seed2",
      "E9-10tabs-kill30-seed1",
      "E9-10tabs-kill30-seed2",
    ],
  );
});

test("a run carries the axes it was expanded from", () => {
  const [run] = expandRuns({ ...base, tabs: [10], killRates: [0.5], epochs: 3 });
  assert.equal(run.tabs, 10);
  assert.equal(run.killRate, 0.5);
  assert.equal(run.epochs, 3);
  assert.equal(run.seed, 1);
  assert.equal(run.experiment, "E9");
  assert.equal(run.strategy, undefined, "no strategy means the coordinator keeps its default");
});

test("strategies and slow tabs show up in the run id", () => {
  const runs = expandRuns({
    ...base,
    strategies: ["drop", "down-weight"],
    slowFraction: 0.3,
    slowFactor: 3,
  });
  assert.deepEqual(
    runs.map((r) => r.runId),
    ["E9-1tabs-kill0-drop-slow30x3-seed1", "E9-1tabs-kill0-down-weight-slow30x3-seed1"],
  );
  assert.equal(runs[0].strategy, "drop");
  assert.equal(runs[0].slowFactor, 3);
});

test("a target accuracy reaches the runs, and stays absent when the config omits it", () => {
  // E1's metric is the accuracy after a fixed five epochs, so it must not stop
  // early; E2's is the wall-clock time to 95%, so it must.
  assert.equal(expandRuns(base)[0].targetAccuracy, undefined);
  assert.equal(expandRuns({ ...base, targetAccuracy: 0.95 })[0].targetAccuracy, 0.95);
});

test("a run id is usable as a folder name", () => {
  for (const run of expandRuns({ ...base, strategies: ["down-weight"], slowFraction: 0.3, slowFactor: 3 })) {
    assert.match(run.runId, /^[A-Za-z0-9._-]+$/, run.runId);
  }
});

test("the real configs all parse and expand", async () => {
  for (const id of ["E1", "E2", "E3", "E4", "E5"]) {
    const cfg = await readConfig(fileURLToPath(new URL(`../../experiments/configs/${id}.json`, import.meta.url)));
    assert.equal(cfg.id, id);
    const runs = expandRuns(cfg);
    assert.ok(runs.length >= cfg.seeds, `${id} expanded to nothing`);
    assert.equal(new Set(runs.map((r) => r.runId)).size, runs.length, `${id} has duplicate run ids`);
  }
});

test("a broken config is refused, with the file and field named", () => {
  const cases: Array<[string, RegExp]> = [
    ["not json", /E\.json: /],
    [JSON.stringify({ ...base, id: "" }), /id must be a non-empty string/],
    [JSON.stringify({ ...base, tabs: [] }), /tabs must be a non-empty array/],
    [JSON.stringify({ ...base, tabs: [0] }), /tabs has 0/],
    [JSON.stringify({ ...base, killRates: [2] }), /killRates has 2/],
    [JSON.stringify({ ...base, epochs: 0 }), /epochs must be a whole number/],
    [JSON.stringify({ ...base, seeds: 1.5 }), /seeds must be a whole number/],
    [JSON.stringify({ ...base, strategies: ["median"] }), /strategies has "median"/],
    [JSON.stringify({ ...base, slowFraction: 1.5 }), /slowFraction must be between 0 and 1/],
    [JSON.stringify({ ...base, slowFactor: 0.5 }), /slowFactor must be at least 1/],
    [JSON.stringify({ ...base, targetAccuracy: 0 }), /targetAccuracy must be above 0 and at most 1/],
    [JSON.stringify({ ...base, targetAccuracy: 1.2 }), /targetAccuracy must be above 0 and at most 1/],
  ];
  for (const [text, message] of cases) {
    assert.throws(() => parseConfig(text, "E.json"), message, text.slice(0, 60));
  }
});
