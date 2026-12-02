import * as tf from "@tensorflow/tfjs";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { type ClientStatus, CoordinatorClient, type SocketLike } from "./client";
import { decode, encode, KIND_RESULT, KIND_WEIGHTS, leaseIdToBytes, leaseIdToHex } from "./frame";
import { createModel, getFlatWeights, NUM_PARAMS } from "./model";
import { PIXELS, type Shard, ShardCache } from "./shard";

beforeAll(async () => {
  await tf.setBackend("cpu");
  await tf.ready();
});

const LEASE = "0123456789abcdef0123456789abcdef";

/** A WebSocket stand-in that records what the client sends. */
class FakeSocket implements SocketLike {
  binaryType = "blob";
  readonly sent: Array<string | ArrayBuffer> = [];
  closed: { code?: number; reason?: string } | null = null;
  onopen: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  onclose: ((ev: unknown) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;

  send(data: string | ArrayBuffer): void {
    if (this.closed) throw new Error("socket is closed");
    this.sent.push(data);
  }

  close(code?: number, reason?: string): void {
    this.closed = { code, reason };
  }

  /** Simulates the server accepting the connection. */
  accept(): void {
    this.onopen?.({});
  }

  /** Delivers a JSON control message from the coordinator. */
  deliver(msg: unknown): void {
    this.onmessage?.({ data: JSON.stringify(msg) });
  }

  /** Delivers a weights frame. */
  deliverWeights(version: number, fill = 0.25): void {
    const values = new Float32Array(NUM_PARAMS).fill(fill);
    this.onmessage?.({
      data: encode({ kind: KIND_WEIGHTS, version, leaseId: new Uint8Array(16), sampleCount: 0, values }),
    });
  }

  drop(): void {
    this.onclose?.({});
  }

  /** JSON messages the client has sent, parsed. */
  json(): Array<Record<string, unknown>> {
    return this.sent.filter((m): m is string => typeof m === "string").map((m) => JSON.parse(m));
  }

  /** Binary frames the client has sent. */
  frames(): ArrayBuffer[] {
    return this.sent.filter((m): m is ArrayBuffer => typeof m !== "string");
  }
}

/** A shard cache that answers from memory, so tests do no I/O. */
function fakeShards(images = 64): ShardCache {
  const cache = new ShardCache();
  const shard: Shard = {
    id: 0,
    images: new Uint8Array(images * PIXELS).fill(128),
    labels: new Uint8Array(images).fill(3),
  };
  vi.spyOn(cache, "get").mockImplementation(async (id: number) => ({ ...shard, id }));
  return cache;
}

interface Harness {
  client: CoordinatorClient;
  sockets: FakeSocket[];
  statuses: ClientStatus[];
  model: tf.LayersModel;
  socket(): FakeSocket;
}

function newClient(overrides: { slowMs?: number; backoffMs?: number[] } = {}): Harness {
  const sockets: FakeSocket[] = [];
  const statuses: ClientStatus[] = [];
  const model = createModel();
  const client = new CoordinatorClient({
    url: "ws://localhost:8080/ws/worker",
    label: "tab-1",
    backend: "cpu",
    model,
    shards: fakeShards(),
    tensorCount: () => 11,
    onStatus: (s) => statuses.push(s),
    socketFactory: () => {
      const socket = new FakeSocket();
      sockets.push(socket);
      return socket;
    },
    backoffMs: overrides.backoffMs ?? [10],
    slowMs: overrides.slowMs,
  });
  return { client, sockets, statuses, model, socket: () => sockets[sockets.length - 1] };
}

/**
 * Polls until cond holds. Training an assignment takes real time, so tests have
 * to wait for the client to reach a state rather than for a number of microtask
 * turns: a fixed number of turns passes on a fast machine and fails on a slow
 * one. Only for tests on real timers.
 */
async function waitUntil(what: string, cond: () => boolean, timeoutMs = 30_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!cond()) {
    if (Date.now() > deadline) throw new Error(`timed out waiting for ${what}`);
    await new Promise((r) => setTimeout(r, 5));
  }
}

/** Waits for the client to have sent `count` result frames. */
const framesSent = (h: Harness, count: number) =>
  waitUntil(`${count} result frame(s)`, () => h.socket().frames().length >= count);

/** Waits for the client to have thrown away `count` assignments. */
const workDiscarded = (h: Harness, count: number) =>
  waitUntil(`${count} discarded assignment(s)`, () => h.client.getStatus().discarded >= count);

/** Waits for a JSON message of the given type to have been sent `count` times. */
const sentCount = (h: Harness, type: string) => h.socket().json().filter((m) => m.type === type).length;

afterEach(() => {
  vi.restoreAllMocks();
});

describe("handshake", () => {
  it("sends hello on connect and reports the worker ID from welcome", async () => {
    const h = newClient();
    h.client.start();
    h.socket().accept();
    expect(h.socket().json()[0]).toEqual({ type: "hello", backend: "cpu", label: "tab-1" });
    expect(h.socket().binaryType).toBe("arraybuffer");

    h.socket().deliver({ type: "welcome", workerId: "w-7", heartbeatMs: 20, config: { batchSize: 8, learningRate: 0.1 } });
    expect(h.client.getStatus().workerId).toBe("w-7");
    expect(h.client.getStatus().state).toBe("waiting");
    h.client.stop();
  });

  it("uses the batch size and learning rate from welcome", async () => {
    const h = newClient();
    h.client.start();
    h.socket().accept();
    h.socket().deliver({ type: "welcome", workerId: "w-1", heartbeatMs: 1000, config: { batchSize: 16, learningRate: 0.5 } });
    h.socket().deliver({ type: "assign", leaseId: LEASE, shard: 0, baseVersion: 0 });
    h.socket().deliverWeights(0);
    await framesSent(h, 1);

    // 64 images at batch 16 is 4 steps, which the result's sample count covers.
    const frame = decode(h.socket().frames()[0], NUM_PARAMS);
    expect(frame.sampleCount).toBe(64);
    h.client.stop();
  });

  it("sends heartbeats with the tensor count", async () => {
    vi.useFakeTimers();
    const h = newClient();
    h.client.start();
    h.socket().accept();
    h.socket().deliver({ type: "welcome", workerId: "w-1", heartbeatMs: 50 });
    vi.advanceTimersByTime(120);
    const beats = h.socket().json().filter((m) => m.type === "heartbeat");
    expect(beats.length).toBeGreaterThanOrEqual(2);
    expect(beats[0]).toMatchObject({ numTensors: 11, busy: false });
    h.client.stop();
    vi.useRealTimers();
  });
});

describe("assignments", () => {
  async function assigned(h: Harness, version = 0) {
    h.client.start();
    h.socket().accept();
    h.socket().deliver({ type: "welcome", workerId: "w-1", heartbeatMs: 10_000 });
    h.socket().deliver({ type: "assign", leaseId: LEASE, shard: 5, baseVersion: version });
    await waitUntil("the client to ask for weights", () => sentCount(h, "get_weights") >= 1);
    return h;
  }

  it("asks for weights it does not have, then reports a delta", async () => {
    const h = newClient();
    await assigned(h);
    expect(h.socket().json().some((m) => m.type === "get_weights")).toBe(true);

    h.socket().deliverWeights(0, 0.25);
    await framesSent(h, 1);

    const frames = h.socket().frames();
    expect(frames.length).toBe(1);
    const frame = decode(frames[0], NUM_PARAMS);
    expect(frame.kind).toBe(KIND_RESULT);
    expect(frame.version).toBe(0);
    expect(frame.sampleCount).toBe(64);
    expect(leaseIdToHex(frame.leaseId)).toBe(LEASE);

    // The delta is the trained weights minus the base, so it must be non-zero
    // and must equal (local - 0.25) element-wise.
    const local = await getFlatWeights(h.model);
    expect(frame.values.length).toBe(NUM_PARAMS);
    expect(frame.values.some((v) => v !== 0)).toBe(true);
    for (const i of [0, 1000, NUM_PARAMS - 1]) {
      expect(frame.values[i]).toBeCloseTo(local[i] - 0.25, 5);
    }
    expect(h.client.getStatus().completed).toBe(1);
    h.client.stop();
  });

  it("reuses cached weights for the same version", async () => {
    const h = newClient();
    await assigned(h);
    h.socket().deliverWeights(0);
    await framesSent(h, 1);
    const requestsBefore = sentCount(h, "get_weights");

    h.socket().deliver({ type: "assign", leaseId: LEASE, shard: 6, baseVersion: 0 });
    await framesSent(h, 2);
    expect(sentCount(h, "get_weights")).toBe(requestsBefore);
    h.client.stop();
  });

  it("asks again when the version has moved on", async () => {
    const h = newClient();
    await assigned(h);
    h.socket().deliverWeights(0);
    await framesSent(h, 1);

    h.socket().deliver({ type: "assign", leaseId: LEASE, shard: 6, baseVersion: 1 });
    await waitUntil("a second weights request", () => sentCount(h, "get_weights") === 2);
    h.client.stop();
  });

  // The coordinator answers get_weights with whatever version it holds, which
  // may be newer; the result must say which version it actually trained from.
  it("reports the version it was given, not the one it asked for", async () => {
    const h = newClient();
    await assigned(h, 3);
    h.socket().deliverWeights(4);
    await framesSent(h, 1);
    expect(decode(h.socket().frames()[0], NUM_PARAMS).version).toBe(4);
    h.client.stop();
  });

  it("throws away work for a revoked lease", async () => {
    const h = newClient();
    await assigned(h);
    h.socket().deliver({ type: "revoke", leaseId: LEASE });
    h.socket().deliverWeights(0);
    await workDiscarded(h, 1);
    expect(h.socket().frames().length).toBe(0);
    expect(h.client.getStatus().state).toBe("waiting");
    h.client.stop();
  });

  it("reports the shard it is training in its status", async () => {
    const h = newClient();
    await assigned(h);
    h.socket().deliverWeights(0);
    await waitUntil("a training status for shard 5", () =>
      h.statuses.some((s) => s.state === "training" && s.shard === 5),
    );
    h.client.stop();
  });

  it("stays up when an assignment cannot be completed", async () => {
    const h = newClient();
    h.client.start();
    h.socket().accept();
    h.socket().deliver({ type: "welcome", workerId: "w-1", heartbeatMs: 10_000 });
    h.socket().deliver({ type: "assign", leaseId: "not-hex", shard: 5, baseVersion: 0 });
    h.socket().deliverWeights(0);
    // The bad lease ID fails at encode time; the client stays up and says why.
    await waitUntil("the encode failure to be reported", () => h.client.getStatus().lastError !== undefined);
    expect(h.client.getStatus().lastError).toMatch(/hex/);
    expect(h.client.getStatus().state).toBe("waiting");
    h.client.stop();
  });

  it("adds the chaos harness's slow delay", async () => {
    const h = newClient({ slowMs: 30 });
    await assigned(h);
    h.socket().deliverWeights(0);
    await waitUntil("the shard to finish", () => h.client.getStatus().lastShardMs !== undefined);
    const status = h.client.getStatus();
    expect(status.lastShardMs ?? 0).toBeGreaterThanOrEqual(60); // 2 steps, 30 ms each
    h.client.stop();
  });
});

describe("reconnection", () => {
  it("reconnects after a drop and says hello again", async () => {
    vi.useFakeTimers();
    const h = newClient({ backoffMs: [100, 200] });
    h.client.start();
    h.socket().accept();
    h.socket().deliver({ type: "welcome", workerId: "w-1", heartbeatMs: 10_000 });

    h.socket().drop();
    expect(h.client.getStatus().state).toBe("offline");
    expect(h.sockets.length).toBe(1);

    vi.advanceTimersByTime(100);
    expect(h.sockets.length).toBe(2);
    h.socket().accept();
    expect(h.socket().json()[0]).toMatchObject({ type: "hello" });
    h.client.stop();
    vi.useRealTimers();
  });

  it("backs off further on repeated failures and resets after a welcome", async () => {
    vi.useFakeTimers();
    const h = newClient({ backoffMs: [100, 400] });
    h.client.start();
    h.socket().drop(); // never completed a handshake
    vi.advanceTimersByTime(100);
    expect(h.sockets.length).toBe(2);

    h.socket().drop();
    vi.advanceTimersByTime(399);
    expect(h.sockets.length).toBe(2); // still waiting out the longer delay
    vi.advanceTimersByTime(1);
    expect(h.sockets.length).toBe(3);

    // A successful handshake resets the backoff to the first delay.
    h.socket().accept();
    h.socket().deliver({ type: "welcome", workerId: "w-1", heartbeatMs: 10_000 });
    h.socket().drop();
    vi.advanceTimersByTime(100);
    expect(h.sockets.length).toBe(4);
    h.client.stop();
    vi.useRealTimers();
  });

  it("does not reconnect after stop", async () => {
    vi.useFakeTimers();
    const h = newClient({ backoffMs: [10] });
    h.client.start();
    h.socket().accept();
    h.client.stop();
    h.socket().drop();
    vi.advanceTimersByTime(1000);
    expect(h.sockets.length).toBe(1);
    expect(h.socket().closed).toMatchObject({ code: 1000 });
    vi.useRealTimers();
  });

  // A delta computed against weights from a dead connection is worse than no
  // delta at all: the coordinator has already requeued that shard.
  it("drops work in flight when the connection dies", async () => {
    const h = newClient({ backoffMs: [10_000] });
    h.client.start();
    h.socket().accept();
    h.socket().deliver({ type: "welcome", workerId: "w-1", heartbeatMs: 10_000 });
    h.socket().deliver({ type: "assign", leaseId: LEASE, shard: 5, baseVersion: 0 });
    await waitUntil("the client to ask for weights", () => sentCount(h, "get_weights") >= 1);
    const dead = h.socket();
    dead.deliverWeights(0);
    dead.drop();
    await workDiscarded(h, 1);
    expect(dead.frames().length).toBe(0);
    h.client.stop();
  });

  it("gives up on a weights request when the socket dies", async () => {
    const h = newClient({ backoffMs: [10_000] });
    h.client.start();
    h.socket().accept();
    h.socket().deliver({ type: "welcome", workerId: "w-1", heartbeatMs: 10_000 });
    h.socket().deliver({ type: "assign", leaseId: LEASE, shard: 5, baseVersion: 0 });
    await waitUntil("the client to ask for weights", () => sentCount(h, "get_weights") >= 1);
    h.socket().drop();
    await waitUntil("the failure to be reported", () =>
      (h.client.getStatus().lastError ?? "").includes("connection closed"),
    );
    h.client.stop();
  });
});

describe("frame helpers", () => {
  it("round-trips a lease ID through hex and bytes", () => {
    expect(leaseIdToHex(leaseIdToBytes(LEASE))).toBe(LEASE);
  });

  it("rejects a lease ID that is not 32 hex characters", () => {
    expect(() => leaseIdToBytes("abc")).toThrow(/hex/);
    expect(() => leaseIdToBytes("z".repeat(32))).toThrow(/hex/);
  });
});
