// Run with: cd harness && npm test
//
// These cover the parts that need no Go binary and no browser: the command line
// a run turns into, the epoch poll, and the config a run folder keeps.
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { mkdtemp, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

import { expandRuns, type ExperimentConfig } from "./config";
import {
  coordinatorArgs,
  DEFAULT_OPTIONS,
  saveRunConfig,
  startCoordinator,
  type Status,
  waitForEpochs,
} from "./coordinator";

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

test("waitForEpochs returns once the run has done its epochs, reporting each one", async () => {
  const epochs = [0, 0, 1, 1, 2];
  let served = 0;
  const { url, close } = await fakeStatus(() => ({ epoch: epochs[Math.min(served++, epochs.length - 1)] }));
  try {
    const seen: number[] = [];
    const final = await waitForEpochs(url, { epochs: 2 }, (s) => seen.push(s.epoch), 10_000, 1);
    assert.equal(final.epoch, 2);
    assert.deepEqual(seen, [0, 1, 2], "one progress line per completed epoch, not per poll");
  } finally {
    await close();
  }
});

test("waitForEpochs gives up rather than hanging on a run that stopped progressing", async () => {
  const { url, close } = await fakeStatus(() => ({ epoch: 0 }));
  try {
    await assert.rejects(() => waitForEpochs(url, { epochs: 5 }, () => {}, 50, 1), /reached epoch 0 of 5/);
  } finally {
    await close();
  }
});

test("a target accuracy ends the run before its epochs are up", async () => {
  const accuracies = [0.9, 0.94, 0.96];
  let served = 0;
  const { url, close } = await fakeStatus(() => ({
    epoch: 0,
    accuracy: accuracies[Math.min(served++, accuracies.length - 1)],
  }));
  try {
    const final = await waitForEpochs(url, { epochs: 20, accuracy: 0.95 }, () => {}, 10_000, 1);
    assert.equal(final.accuracy, 0.96, "it should stop on the first poll at or above the target");
    assert.equal(final.epoch, 0, "without the target this run would have gone to epoch 20");
  } finally {
    await close();
  }
});

test("a run folder keeps the configuration it ran with", async () => {
  const runsDir = await mkdtemp(join(tmpdir(), "harness-"));
  const [run] = expandRuns(base);
  // saveRunConfig reads runsDir the way the coordinator does, from the
  // repository root, and takes an absolute path as given.
  const path = await saveRunConfig(runsDir, run.runId, { run, backends: ["webgpu"] });
  const saved = JSON.parse(await readFile(path, "utf8")) as { run: typeof run; backends: string[] };
  assert.equal(saved.run.runId, run.runId);
  assert.equal(saved.run.killRate, 0.3);
  assert.deepEqual(saved.backends, ["webgpu"]);
});

/** A stand-in coordinator: one /status endpoint answering whatever the test says. */
async function fakeStatus(next: () => Partial<Status>): Promise<{ url: string; close: () => Promise<void> }> {
  const server = createServer((req, res) => {
    if (req.url !== "/status") {
      res.writeHead(404).end();
      return;
    }
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ version: 0, round: 0, accuracy: 0, loss: 0, workers: [], ...next() }));
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  if (address === null || typeof address === "string") throw new Error("no port");
  return {
    url: `http://127.0.0.1:${address.port}`,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

test("a coordinator already on the port is refused, not adopted", async () => {
  // It answers /status, so without this check a run would drive it, measure its
  // training and write a run folder that looks real.
  const { url, close } = await fakeStatus(() => ({ epoch: 7 }));
  try {
    const [run] = expandRuns(base);
    const port = Number(new URL(url).port);
    await assert.rejects(
      () => startCoordinator(run, { ...DEFAULT_OPTIONS, port }),
      /already answering/,
    );
  } finally {
    await close();
  }
});
