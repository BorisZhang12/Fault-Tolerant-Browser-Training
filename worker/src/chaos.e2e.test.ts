// Milestone 4's done line: close a tab mid-round and training goes on. Tabs are
// killed while they are training, a replacement opens for each one, and the run
// still completes a whole epoch at the accuracy an undisturbed run reaches.
//
// An epoch is every shard returned once, so finishing one is the assertion that
// matters here: the shards the killed tabs were holding were requeued and
// trained by someone else, and none of them was silently dropped.
//
//	./coordinator/bin/coordinator -addr :8080 -run-id m4   # in another shell
//	cd worker && COORDINATOR_URL=http://localhost:8080 npx vitest run src/chaos.e2e.test.ts
//
// Environment: E2E_WORKERS (default 3), E2E_EPOCHS (default 1),
// E2E_KILLS (default 3), E2E_KILL_EVERY_MS (default 15000),
// E2E_MIN_ACCURACY (default 0.85).
//
// Killing a tab here closes its WebSocket, which is what closing a real tab
// does. The other way a tab dies, going quiet while holding its socket open, is
// covered by the coordinator's own tests, because a frozen tab cannot be
// imitated by a client that is working correctly.
import * as tf from "@tensorflow/tfjs";
import { beforeAll, describe, expect, it } from "vitest";

import { CoordinatorClient } from "./client";
import { createModel } from "./model";
import { ShardCache } from "./shard";

const url = process.env.COORDINATOR_URL;
const workerCount = Number(process.env.E2E_WORKERS ?? 3);
const epochs = Number(process.env.E2E_EPOCHS ?? 1);
const kills = Number(process.env.E2E_KILLS ?? 3);
const killEveryMs = Number(process.env.E2E_KILL_EVERY_MS ?? 15_000);
const minAccuracy = Number(process.env.E2E_MIN_ACCURACY ?? 0.85);

interface Status {
  version: number;
  round: number;
  epoch: number;
  accuracy: number;
  loss: number;
  numShards: number;
  doneShards: number;
  pending: number;
  openLeases: number;
  workers: Array<{ id: string; label: string; state: string }>;
}

async function status(): Promise<Status> {
  const res = await fetch(`${url}/status`);
  if (!res.ok) throw new Error(`GET /status: ${res.status}`);
  return (await res.json()) as Status;
}

describe.skipIf(!url)("training through tab deaths", () => {
  beforeAll(async () => {
    await tf.setBackend("cpu");
    await tf.ready();
  });

  it(
    `completes ${epochs} epoch(s) with ${workerCount} tabs and ${kills} deaths`,
    async () => {
      // One cache for all of them: the shards are identical bytes, and this
      // test is about surviving failures, not about downloads.
      const shards = new ShardCache(url);
      const live = new Map<string, CoordinatorClient>();
      let opened = 0;

      const open = (): string => {
        const label = `tab-${++opened}`;
        const client = new CoordinatorClient({
          url: `${url!.replace(/^http/, "ws")}/ws/worker`,
          label,
          backend: "cpu",
          model: createModel(),
          shards,
          tensorCount: () => tf.memory().numTensors,
        });
        client.start();
        live.set(label, client);
        return label;
      };

      for (let i = 0; i < workerCount; i++) open();

      let killed = 0;
      let killer: ReturnType<typeof setInterval> | null = null;
      try {
        await waitFor("every tab to join", async () => (await status()).workers.length === workerCount);

        // Kill whichever tab is mid-shard and open a replacement, the way the
        // chaos harness will. Nothing tells the coordinator in advance: it sees
        // a socket close, revokes the lease and requeues the shard.
        killer = setInterval(() => {
          if (killed >= kills) return;
          const victim = [...live.entries()].find(([, c]) => c.getStatus().state === "training");
          if (!victim) return;
          const [label, client] = victim;
          const shard = client.getStatus().shard;
          client.stop();
          live.delete(label);
          killed++;
          console.log(`killed ${label} while it was training shard ${shard} (${killed}/${kills})`);
          open();
        }, killEveryMs);

        const started = Date.now();
        let last = await status();
        let reported = -1;
        await waitFor(
          `${epochs} epoch(s)`,
          async () => {
            last = await status();
            if (last.epoch > reported) {
              reported = last.epoch;
              console.log(
                `epoch ${last.epoch}/${epochs}: accuracy ${(100 * last.accuracy).toFixed(2)}%, ` +
                  `loss ${last.loss.toFixed(4)}, version ${last.version}, round ${last.round}, ` +
                  `${killed} deaths, ${((Date.now() - started) / 1000).toFixed(1)} s`,
              );
            }
            return last.epoch >= epochs && killed >= kills;
          },
          45 * 60_000,
        );

        console.log(
          `done: ${last.epoch} epochs through ${killed} tab deaths, ${last.round} rounds, ` +
            `version ${last.version}, accuracy ${(100 * last.accuracy).toFixed(2)}%`,
        );

        expect(killed).toBe(kills);
        // The epoch completed, so every shard the killed tabs were holding came
        // back through another tab: no work was lost and the model is intact.
        expect(last.epoch).toBeGreaterThanOrEqual(epochs);
        expect(last.accuracy).toBeGreaterThanOrEqual(minAccuracy);

        // The pool refills and the dead tabs leave no lease behind, but neither
        // is instant: the last replacement was still opening its socket when the
        // epoch closed, and a dead tab's lease is revoked when the coordinator
        // notices the close. Waiting for both is the assertion; a timeout here
        // means they never happened.
        await waitFor("the pool to refill and the dead tabs' leases to go", async () => {
          const end = await status();
          return end.workers.length === workerCount && end.openLeases <= workerCount;
        });
      } finally {
        if (killer !== null) clearInterval(killer);
        live.forEach((c) => c.stop());
      }
    },
    50 * 60_000,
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
