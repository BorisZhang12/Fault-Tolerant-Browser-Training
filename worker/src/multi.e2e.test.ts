// Milestone 3's done line: several workers training together reach the accuracy
// a single tab reached alone. Each client here is a tab's worth of work driven
// by the same code the page runs, talking to a live coordinator over a real
// WebSocket; only the GPU backend is missing, since Node trains on the CPU.
//
//	./coordinator/bin/coordinator -addr :8080 -run-id m3   # in another shell
//	cd worker && COORDINATOR_URL=http://localhost:8080 npx vitest run src/multi.e2e.test.ts
//
// Environment: E2E_WORKERS (default 5), E2E_EPOCHS (default 5),
// E2E_MIN_ACCURACY (default 0.93).
//
// The default threshold is below milestone 2's single-tab 96.73% on purpose. A
// round averages one delta per worker, so five workers update the model 20
// times per epoch where one worker updates it 100 times: the same epochs move
// the weights less far. Five workers do reach the single-tab accuracy, but they
// need about three times the epochs to do it (README, milestone 3). This test
// is the regression guard for that measured trajectory, not the comparison
// itself; raise E2E_EPOCHS to watch the two meet.
import * as tf from "@tensorflow/tfjs";
import { beforeAll, describe, expect, it } from "vitest";

import { CoordinatorClient } from "./client";
import { createModel } from "./model";
import { ShardCache } from "./shard";

const url = process.env.COORDINATOR_URL;
const workerCount = Number(process.env.E2E_WORKERS ?? 5);
const epochs = Number(process.env.E2E_EPOCHS ?? 5);
const minAccuracy = Number(process.env.E2E_MIN_ACCURACY ?? 0.93);

interface Status {
  version: number;
  round: number;
  epoch: number;
  accuracy: number;
  loss: number;
  numShards: number;
  workers: Array<{ id: string; label: string; state: string }>;
}

async function status(): Promise<Status> {
  const res = await fetch(`${url}/status`);
  if (!res.ok) throw new Error(`GET /status: ${res.status}`);
  return (await res.json()) as Status;
}

describe.skipIf(!url)("many workers training together", () => {
  beforeAll(async () => {
    await tf.setBackend("cpu");
    await tf.ready();
  });

  it(
    `reaches ${minAccuracy * 100}% with ${workerCount} workers over ${epochs} epochs`,
    async () => {
      // One cache for all of them: the shards are identical bytes, and this
      // test is about the protocol and the aggregation, not about downloads.
      const shards = new ShardCache(url);
      const clients = Array.from({ length: workerCount }, (_, i) => {
        const client = new CoordinatorClient({
          url: `${url!.replace(/^http/, "ws")}/ws/worker`,
          label: `tab-${i + 1}`,
          backend: "cpu",
          model: createModel(),
          shards,
          tensorCount: () => tf.memory().numTensors,
        });
        client.start();
        return client;
      });

      try {
        await waitFor("every worker to join", async () => (await status()).workers.length === workerCount);

        const started = Date.now();
        let last = await status();
        let reported = -1;
        await waitFor(
          `${epochs} epochs`,
          async () => {
            last = await status();
            if (last.epoch > reported) {
              reported = last.epoch;
              console.log(
                `epoch ${last.epoch}/${epochs}: accuracy ${(100 * last.accuracy).toFixed(2)}%, ` +
                  `loss ${last.loss.toFixed(4)}, version ${last.version}, round ${last.round}, ` +
                  `${((Date.now() - started) / 1000).toFixed(1)} s`,
              );
            }
            return last.epoch >= epochs;
          },
          40 * 60_000,
        );

        console.log(
          `done: ${workerCount} workers, ${last.epoch} epochs, ${last.round} rounds, ` +
            `version ${last.version}, accuracy ${(100 * last.accuracy).toFixed(2)}%`,
        );
        expect(last.accuracy).toBeGreaterThanOrEqual(minAccuracy);
        // Rounds are as wide as the worker pool, so an epoch of N shards takes
        // about N/workers rounds rather than one round per shard.
        const shards = (await status()).numShards;
        const roundsPerEpoch = last.round / last.epoch;
        expect(roundsPerEpoch).toBeGreaterThanOrEqual(shards / workerCount);
        expect(roundsPerEpoch).toBeLessThan((2 * shards) / workerCount);
      } finally {
        clients.forEach((c) => c.stop());
      }
    },
    45 * 60_000,
  );
});

/** Polls until cond holds, so the test never sleeps for a fixed time. */
async function waitFor(what: string, cond: () => Promise<boolean>, timeoutMs = 60_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await cond()) return;
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error(`timed out waiting for ${what}`);
}
