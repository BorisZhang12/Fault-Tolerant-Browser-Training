// Stateless worker: holds nothing the coordinator cannot rebuild, so killing the
// tab at any point loses at most one shard of work.
//
// Opening this page joins the run. The coordinator assigns one shard per round;
// this tab trains it, reports the weight delta, and waits for the next one.
import * as tf from "@tensorflow/tfjs";
import "@tensorflow/tfjs-backend-webgpu";

import { type ClientStatus, CoordinatorClient } from "./client";
import { createModel, NUM_PARAMS } from "./model";
import { ShardCache } from "./shard";

const statusEl = document.getElementById("status")!;
const logEl = document.getElementById("log");

const params = new URLSearchParams(location.search);
const label = params.get("worker") ?? "tab";
const slowMs = Number(params.get("slow") ?? 0); // chaos harness only: delay per training step

function log(line: string): void {
  const stamped = `${new Date().toLocaleTimeString()}  ${line}`;
  console.log(stamped);
  if (logEl) logEl.textContent = `${stamped}\n${logEl.textContent ?? ""}`;
}

async function initBackend(): Promise<string> {
  if (await tf.setBackend("webgpu").catch(() => false)) return "webgpu";
  await tf.setBackend("webgl");
  return "webgl";
}

/** The coordinator serves this page, so its WebSocket is on the same origin. */
function coordinatorURL(): string {
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  return `${scheme}//${location.host}/ws/worker`;
}

async function main() {
  const backend = await initBackend();
  await tf.ready();
  log(`worker ${label} on ${backend}, ${NUM_PARAMS} parameters, slow=${slowMs}ms`);

  const model = createModel();
  const shards = new ShardCache();
  let lastState = "";

  const client = new CoordinatorClient({
    url: coordinatorURL(),
    label,
    backend,
    model,
    shards,
    slowMs,
    tensorCount: () => tf.memory().numTensors,
    onStatus: (status) => {
      render(status, backend, shards);
      if (status.state !== lastState) {
        lastState = status.state;
        log(statusLine(status));
      }
    },
  });
  client.start();

  // A closing tab is a normal event here, but saying goodbye lets the
  // coordinator requeue the shard without waiting for a heartbeat to lapse.
  window.addEventListener("pagehide", () => client.stop());
}

function statusLine(status: ClientStatus): string {
  switch (status.state) {
    case "connecting":
      return "connecting to the coordinator…";
    case "waiting":
      return `joined as ${status.workerId}, waiting for a shard`;
    case "training":
      return `training shard ${status.shard} from version ${status.version}`;
    case "offline":
      return `offline${status.lastError ? `: ${status.lastError}` : ""}, reconnecting`;
  }
}

function render(status: ClientStatus, backend: string, shards: ShardCache): void {
  const lines = [
    `worker ${label} on ${backend}${status.workerId ? ` as ${status.workerId}` : ""}`,
    `state: ${status.state}${status.shard !== undefined ? ` on shard ${status.shard}` : ""}` +
      `${status.version !== undefined ? ` (version ${status.version})` : ""}`,
    `shards completed: ${status.completed}` +
      `${status.lastShardMs !== undefined ? `, last took ${status.lastShardMs.toFixed(0)} ms` : ""}`,
    `tensors ${tf.memory().numTensors}, shard cache ${(shards.bytes() / 1e6).toFixed(1)} MB`,
  ];
  if (status.lastError) lines.push(`last error: ${status.lastError}`);
  statusEl.textContent = lines.join("\n");
}

main().catch((err) => {
  statusEl.textContent = `worker ${label} failed: ${err instanceof Error ? err.message : String(err)}`;
  console.error(err);
});
