// The worker's side of the coordinator protocol. The tab holds nothing the
// coordinator cannot rebuild: a weights cache and at most one assignment in
// flight, so closing it loses that shard and nothing else.
//
// Control messages are JSON text frames; weights and deltas are binary frames.
// On disconnect the client reconnects with backoff and joins as a new worker,
// because the coordinator has already revoked its lease.
import type * as tf from "@tensorflow/tfjs";

import { decode, encode, KIND_RESULT, KIND_WEIGHTS, leaseIdToBytes } from "./frame";
import {
  DEFAULT_TRAIN_CONFIG,
  delta,
  getFlatWeights,
  NUM_PARAMS,
  setFlatWeights,
  type TrainConfig,
} from "./model";
import type { ShardCache } from "./shard";
import { trainShard } from "./train";

/** The part of WebSocket this client uses, so tests can supply their own. */
export interface SocketLike {
  binaryType: string;
  send(data: string | ArrayBuffer): void;
  close(code?: number, reason?: string): void;
  onopen: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
}

export interface ClientOptions {
  /** WebSocket URL of the coordinator, e.g. ws://localhost:8080/ws/worker. */
  url: string;
  label: string;
  backend: string;
  model: tf.LayersModel;
  shards: ShardCache;
  /** Chaos harness only: delay per training step. */
  slowMs?: number;
  /** Called on every state change, for the page and for tests. */
  onStatus?: (status: ClientStatus) => void;
  /** Defaults to the global WebSocket. */
  socketFactory?: (url: string) => SocketLike;
  /**
   * Live tensor count, reported in each heartbeat so the dashboard shows a
   * leak as a rising line. The caller supplies it, which keeps this module
   * independent of any TensorFlow.js backend.
   */
  tensorCount?: () => number;
  /** Reconnect delays in ms; the last one repeats. */
  backoffMs?: number[];
}

export interface ClientStatus {
  state: "connecting" | "waiting" | "training" | "offline";
  workerId?: string;
  /** Shard currently being trained, if any. */
  shard?: number;
  version?: number;
  /** Shards this tab has completed since it started. */
  completed: number;
  /**
   * Shards this tab trained but threw away, because its connection died or the
   * lease was revoked. Wasted work is what experiment E4 measures.
   */
  discarded: number;
  /** Milliseconds the last shard took, including any slow-mode delay. */
  lastShardMs?: number;
  lastError?: string;
}

const DEFAULT_BACKOFF = [1000, 2000, 4000, 10000];
const WEIGHTS_TIMEOUT_MS = 30_000;

interface CachedWeights {
  version: number;
  values: Float32Array;
}

/**
 * Connects a tab to the coordinator and runs the assignments it sends.
 *
 * One assignment is in flight at a time. If the socket drops mid-shard the
 * result is discarded: the coordinator has requeued that shard already, and
 * sending a delta computed against a version from a dead connection would be
 * worse than losing it.
 */
export class CoordinatorClient {
  private socket: SocketLike | null = null;
  private workerId = "";
  private trainCfg: TrainConfig = DEFAULT_TRAIN_CONFIG;
  private heartbeat: ReturnType<typeof setInterval> | null = null;
  private reconnect: ReturnType<typeof setTimeout> | null = null;
  private attempt = 0;
  private stopped = false;
  private weights: CachedWeights | null = null;
  private pendingWeights: ((w: CachedWeights) => void) | null = null;
  private pendingWeightsFailed: ((err: Error) => void) | null = null;
  private busy = false;
  private cancelledLeases = new Set<string>();
  private status: ClientStatus = { state: "offline", completed: 0, discarded: 0 };

  constructor(private readonly opts: ClientOptions) {}

  /** Connects, and keeps reconnecting until stop() is called. */
  start(): void {
    this.stopped = false;
    this.open();
  }

  /** Closes the connection and stops reconnecting. */
  stop(): void {
    this.stopped = true;
    this.clearTimers();
    this.socket?.close(1000, "worker stopping");
    this.socket = null;
    this.update({ state: "offline" });
  }

  /** The current status, the same value passed to onStatus. */
  getStatus(): ClientStatus {
    return { ...this.status };
  }

  private open(): void {
    this.update({ state: "connecting" });
    const factory = this.opts.socketFactory ?? ((url: string) => new WebSocket(url) as SocketLike);
    let socket: SocketLike;
    try {
      socket = factory(this.opts.url);
    } catch (err) {
      this.scheduleReconnect(describe(err));
      return;
    }
    socket.binaryType = "arraybuffer";
    this.socket = socket;

    socket.onopen = () => {
      this.send({ type: "hello", backend: this.opts.backend, label: this.opts.label });
    };
    socket.onmessage = (ev) => {
      void this.receive(ev.data).catch((err) => this.update({ lastError: describe(err) }));
    };
    socket.onclose = () => this.handleClose(socket, "connection closed");
    socket.onerror = () => this.handleClose(socket, "connection error");
  }

  private handleClose(socket: SocketLike, reason: string): void {
    if (this.socket !== socket) return; // a stale socket's event
    this.socket = null;
    this.clearTimers();
    // Work in flight belongs to a lease the coordinator has already revoked.
    this.weights = null;
    this.failPendingWeights(new Error(reason));
    this.scheduleReconnect(reason);
  }

  private scheduleReconnect(reason: string): void {
    this.update({ state: "offline", lastError: reason, workerId: undefined });
    if (this.stopped) return;
    const backoff = this.opts.backoffMs ?? DEFAULT_BACKOFF;
    const delayMs = backoff[Math.min(this.attempt, backoff.length - 1)];
    this.attempt++;
    this.reconnect = setTimeout(() => {
      this.reconnect = null;
      this.open();
    }, delayMs);
  }

  private clearTimers(): void {
    if (this.heartbeat !== null) clearInterval(this.heartbeat);
    if (this.reconnect !== null) clearTimeout(this.reconnect);
    this.heartbeat = null;
    this.reconnect = null;
  }

  private async receive(data: unknown): Promise<void> {
    if (typeof data === "string") return this.handleJSON(data);
    if (data instanceof ArrayBuffer) return this.handleFrame(data);
    // Node's WebSocket can hand over a Blob or a Buffer depending on version.
    if (data instanceof Uint8Array) {
      return this.handleFrame(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer);
    }
    if (typeof Blob !== "undefined" && data instanceof Blob) {
      return this.handleFrame(await data.arrayBuffer());
    }
  }

  private async handleJSON(text: string): Promise<void> {
    const msg = JSON.parse(text) as { type?: string } & Record<string, unknown>;
    switch (msg.type) {
      case "welcome": {
        this.workerId = String(msg.workerId ?? "");
        this.attempt = 0; // a completed handshake resets the backoff
        const cfg = (msg.config ?? {}) as Partial<TrainConfig>;
        this.trainCfg = {
          batchSize: cfg.batchSize ?? DEFAULT_TRAIN_CONFIG.batchSize,
          learningRate: cfg.learningRate ?? DEFAULT_TRAIN_CONFIG.learningRate,
        };
        const everyMs = Number(msg.heartbeatMs ?? 2000);
        this.heartbeat = setInterval(() => this.sendHeartbeat(), everyMs);
        this.update({ state: "waiting", workerId: this.workerId, lastError: undefined });
        break;
      }
      case "assign":
        await this.runAssignment({
          leaseId: String(msg.leaseId),
          shard: Number(msg.shard),
          baseVersion: Number(msg.baseVersion),
        });
        break;
      case "revoke":
        // The coordinator gave this shard to someone else; finish the current
        // pass but throw the delta away.
        this.cancelledLeases.add(String(msg.leaseId));
        break;
      case "error":
        this.update({ lastError: `${msg.code}: ${msg.message}` });
        break;
      default:
        break; // unknown types are ignored, so new ones do not break old tabs
    }
  }

  private handleFrame(buf: ArrayBuffer): void {
    const frame = decode(buf, NUM_PARAMS);
    if (frame.kind !== KIND_WEIGHTS) {
      this.update({ lastError: `unexpected frame kind ${frame.kind}` });
      return;
    }
    const cached = { version: frame.version, values: frame.values };
    this.weights = cached;
    const resolve = this.pendingWeights;
    this.pendingWeights = null;
    this.pendingWeightsFailed = null;
    resolve?.(cached);
  }

  /** Trains one assignment and reports the delta. */
  private async runAssignment(assign: { leaseId: string; shard: number; baseVersion: number }): Promise<void> {
    if (this.busy) {
      // One shard at a time: the coordinator only assigns one per round, so
      // this means a message arrived out of order.
      this.update({ lastError: "assignment arrived while busy" });
      return;
    }
    this.busy = true;
    const socket = this.socket;
    try {
      const shard = await this.opts.shards.get(assign.shard);
      const base = await this.weightsFor(assign.baseVersion);
      if (this.socket !== socket) {
        this.update({ shard: undefined, discarded: this.status.discarded + 1 });
        return; // reconnected while fetching the shard or the weights
      }

      setFlatWeights(this.opts.model, base.values);
      this.update({ state: "training", shard: assign.shard, version: base.version });
      const result = await trainShard(this.opts.model, shard, {
        ...this.trainCfg,
        slowMs: this.opts.slowMs ?? 0,
      });
      const local = await getFlatWeights(this.opts.model);

      if (this.socket !== socket) {
        // The lease died with the connection; this shard's work is wasted.
        this.update({ shard: undefined, discarded: this.status.discarded + 1 });
        return;
      }
      if (this.cancelledLeases.delete(assign.leaseId)) {
        this.update({ state: "waiting", shard: undefined, discarded: this.status.discarded + 1 });
        return;
      }
      this.sendResult(assign.leaseId, base.version, result.samples, delta(local, base.values));
      this.update({
        state: "waiting",
        shard: undefined,
        completed: this.status.completed + 1,
        lastShardMs: result.ms,
      });
    } catch (err) {
      this.update({ state: "waiting", shard: undefined, lastError: describe(err) });
    } finally {
      this.busy = false;
    }
  }

  /**
   * Returns weights to train from, asking the coordinator when the cache does
   * not hold the version it wants. The coordinator answers with whatever
   * version it currently holds, which may be newer if a round closed in
   * between; the delta is then reported against the version actually used.
   */
  private async weightsFor(version: number): Promise<CachedWeights> {
    if (this.weights?.version === version) return this.weights;
    this.send({ type: "get_weights", version });
    return new Promise<CachedWeights>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pendingWeights === wrapped) {
          this.pendingWeights = null;
          this.pendingWeightsFailed = null;
          reject(new Error(`no weights for version ${version} within ${WEIGHTS_TIMEOUT_MS} ms`));
        }
      }, WEIGHTS_TIMEOUT_MS);
      const wrapped = (w: CachedWeights) => {
        clearTimeout(timer);
        resolve(w);
      };
      this.pendingWeights = wrapped;
      this.pendingWeightsFailed = (err: Error) => {
        clearTimeout(timer);
        reject(err);
      };
    });
  }

  private failPendingWeights(err: Error): void {
    const fail = this.pendingWeightsFailed;
    this.pendingWeights = null;
    this.pendingWeightsFailed = null;
    fail?.(err);
  }

  private sendResult(leaseId: string, baseVersion: number, samples: number, values: Float32Array): void {
    this.socket?.send(
      encode({
        kind: KIND_RESULT,
        version: baseVersion,
        leaseId: leaseIdToBytes(leaseId),
        sampleCount: samples,
        values,
      }),
    );
  }

  private sendHeartbeat(): void {
    this.send({ type: "heartbeat", numTensors: this.opts.tensorCount?.() ?? 0, busy: this.busy });
  }

  private send(msg: unknown): void {
    try {
      this.socket?.send(JSON.stringify(msg));
    } catch (err) {
      this.update({ lastError: describe(err) });
    }
  }

  private update(patch: Partial<ClientStatus>): void {
    this.status = { ...this.status, ...patch };
    this.opts.onStatus?.(this.getStatus());
  }
}

function describe(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}
