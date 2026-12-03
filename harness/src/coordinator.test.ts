// Run with: cd harness && npm test
//
// These cover the parts that need no Go binary and no browser, starting with
// the command line a run turns into.
import assert from "node:assert/strict";
import { test } from "node:test";

import { expandRuns, type ExperimentConfig } from "./config";
import { coordinatorArgs, DEFAULT_OPTIONS } from "./coordinator";

const base: ExperimentConfig = {
  id: "E9",
  question: "does it run?",
  tabs: [2],
  killRates: [0.3],
  epochs: 2,
  seeds: 1,
  slowFraction: 0,
  slowFactor: 1,
};

test("a run's command line carries its run ID, seed and strategy", () => {
  const [run] = expandRuns({ ...base, strategies: ["drop"], seeds: 1 });
  const args = coordinatorArgs(run, DEFAULT_OPTIONS);
  assert.deepEqual(args, [
    "-addr",
    ":8080",
    "-run-id",
    run.runId,
    "-runs-dir",
    "runs",
    "-worker-dir",
    "worker/dist",
    "-data-dir",
    "data/mnist",
    "-seed",
    "1",
    "-strategy",
    "drop",
  ]);
});

test("no strategy in the config leaves the coordinator's default alone", () => {
  const [run] = expandRuns(base);
  assert.ok(!coordinatorArgs(run, DEFAULT_OPTIONS).includes("-strategy"));
});

test("each seed gets its own seed flag", () => {
  const seeds = expandRuns({ ...base, seeds: 3 }).map((run) => {
    const args = coordinatorArgs(run, DEFAULT_OPTIONS);
    return args[args.indexOf("-seed") + 1];
  });
  assert.deepEqual(seeds, ["1", "2", "3"]);
});
