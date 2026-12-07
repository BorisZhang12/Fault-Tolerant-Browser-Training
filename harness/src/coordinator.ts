// Every run gets its own coordinator process, so it gets its own run folder,
// seed and strategy, and nothing carries over from the run before it. The
// harness starts one, waits for the epochs the run asks for, and stops it.
//
// The coordinator must already be built (`make coordinator`), and MNIST already
// downloaded (`make data`), both of which `make experiment` does first.
import { spawn, type ChildProcess } from "node:child_process";
import { access, mkdir, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import type { RunSpec } from "./config";

/** The repository root: the coordinator resolves its data and runs dirs from here. */
export const repoRoot = fileURLToPath(new URL("../..", import.meta.url));

export interface Options {
  port: number;
  runsDir: string;
  workerDir: string;
  dataDir: string;
  /** Milliseconds to wait for the coordinator to answer /status. */
  startupMs: number;
}

export const DEFAULT_OPTIONS: Options = {
  port: 8080,
  runsDir: "runs",
  workerDir: "worker/dist",
  dataDir: "data/mnist",
  startupMs: 30_000,
};

/** The fields of GET /status this harness reads. */
export interface Status {
  version: number;
  round: number;
  epoch: number;
  accuracy: number;
  loss: number;
  numShards: number;
  doneShards: number;
  pending: number;
  openLeases: number;
  workers: Array<{ id: string; label: string; backend: string; state: string; shard?: number }>;
}

export interface Coordinator {
  /** Base URL, e.g. http://127.0.0.1:8080. */
  url: string;
  args: string[];
  status(): Promise<Status>;
  /** Stops the process and resolves once it has exited. */
  stop(): Promise<void>;
}

/** The command line one run needs. Config the run does not vary is left at its default. */
export function coordinatorArgs(spec: RunSpec, opts: Options): string[] {
  const args = [
    "-addr",
    `:${opts.port}`,
    "-run-id",
    spec.runId,
    "-runs-dir",
    opts.runsDir,
    "-worker-dir",
    opts.workerDir,
    "-data-dir",
    opts.dataDir,
    "-seed",
    String(spec.seed),
  ];
  if (spec.strategy !== undefined) args.push("-strategy", spec.strategy);
  return args;
}

/** Starts a coordinator for one run and waits until it answers /status. */
export async function startCoordinator(spec: RunSpec, opts: Options = DEFAULT_OPTIONS): Promise<Coordinator> {
  const url = `http://127.0.0.1:${opts.port}`;
  // A coordinator already on this port answers /status, and the run below would
  // then drive someone else's training and write a run folder for it: a result
  // that looks real and measures nothing. Our own process would have failed to
  // bind, but its exit arrives too late to notice.
  if (await answers(url)) {
    throw new Error(`something is already answering ${url}/status; stop it before starting a run`);
  }

  const args = coordinatorArgs(spec, opts);
  const child = spawn(await binaryPath(), args, { cwd: repoRoot, stdio: ["ignore", "ignore", "pipe"] });

  // Kept for the error message when a coordinator fails to come up, which is
  // nearly always missing MNIST or a port already in use.
  let log = "";
  child.stderr?.setEncoding("utf8");
  child.stderr?.on("data", (chunk: string) => {
    log = (log + chunk).slice(-4000);
  });

  let exit: { code: number | null; signal: string | null } | null = null;
  child.on("exit", (code, signal) => {
    exit = { code, signal };
  });
  // Without this the default 'error' handler throws out of the event loop and
  // takes the whole experiment down, instead of failing this one run.
  child.on("error", (err) => {
    log = `${log}
${err.message}`;
    if (exit === null) exit = { code: null, signal: null };
  });

  const coordinator: Coordinator = {
    url,
    args,
    status: () => fetchStatus(url),
    stop: () => stopChild(child, () => exit !== null),
  };

  const deadline = Date.now() + opts.startupMs;
  for (;;) {
    if (exit !== null) throw new Error(`coordinator exited before it came up: ${log.trim() || "no output"}`);
    try {
      await fetchStatus(url);
      return coordinator;
    } catch {
      if (Date.now() >= deadline) {
        await coordinator.stop();
        throw new Error(`coordinator did not answer ${url}/status within ${opts.startupMs} ms: ${log.trim()}`);
      }
      await sleep(250);
    }
  }
}

// `make coordinator` builds into bin/, so Go names the file for the platform.
// Windows cannot execute the extension-less name even when the file is there,
// so an .exe is not optional here, it is the only thing that will spawn.
async function binaryPath(): Promise<string> {
  const base = join(repoRoot, "coordinator", "bin", "coordinator");
  const candidates = process.platform === "win32" ? [`${base}.exe`] : [base, `${base}.exe`];
  for (const candidate of candidates) {
    try {
      await access(candidate);
      return candidate;
    } catch {
      // try the next one
    }
  }
  throw new Error(`no coordinator binary at ${candidates.join(" or ")}; run: make coordinator`);
}

// The coordinator's run log is written a line at a time, straight to the file,
// so stopping it abruptly loses nothing. It holds no other state to flush:
// weights live only in memory until the checkpoints of a later milestone.
async function stopChild(child: ChildProcess, hasExited: () => boolean): Promise<void> {
  if (hasExited()) return;
  const exited = new Promise<void>((resolve) => child.once("exit", () => resolve()));
  child.kill();
  await exited;
}

async function answers(url: string): Promise<boolean> {
  try {
    await fetchStatus(url);
    return true;
  } catch {
    return false;
  }
}

export async function fetchStatus(url: string): Promise<Status> {
  const res = await fetch(`${url}/status`);
  if (!res.ok) throw new Error(`GET ${url}/status: ${res.status}`);
  return (await res.json()) as Status;
}

/** What ends a run: its epochs, or an accuracy it was only waiting to reach. */
export interface Until {
  epochs: number;
  accuracy?: number;
}

/**
 * Polls /status until the run has finished its epochs, or reached the accuracy
 * it was waiting for, whichever comes first. onEpoch is called once per
 * completed epoch, for the progress line.
 *
 * The accuracy here only stops the polling early. The time it took to get there
 * is read back out of metrics.jsonl by experiments/plot.py, which is where every
 * measurement comes from.
 */
export async function waitForEpochs(
  url: string,
  until: Until,
  onEpoch: (status: Status) => void,
  timeoutMs: number,
  pollMs = 500,
): Promise<Status> {
  const deadline = Date.now() + timeoutMs;
  let reported = -1;
  for (;;) {
    const status = await fetchStatus(url);
    if (status.epoch > reported) {
      reported = status.epoch;
      onEpoch(status);
    }
    if (until.accuracy !== undefined && status.accuracy >= until.accuracy) return status;
    if (status.epoch >= until.epochs) return status;
    if (Date.now() >= deadline) {
      const target = until.accuracy === undefined ? "" : ` and accuracy ${status.accuracy} of ${until.accuracy}`;
      throw new Error(`run reached epoch ${status.epoch} of ${until.epochs}${target} in ${timeoutMs} ms`);
    }
    await sleep(pollMs);
  }
}

/**
 * Writes a run's configuration next to its logs, so the run folder explains
 * itself. runsDir is read the way the coordinator reads it, relative to the
 * repository root, and an absolute path is taken as given.
 */
export async function saveRunConfig(runsDir: string, runId: string, record: unknown): Promise<string> {
  const dir = resolve(repoRoot, runsDir, runId);
  await mkdir(dir, { recursive: true });
  const path = join(dir, "config.json");
  await writeFile(path, `${JSON.stringify(record, null, 2)}\n`);
  return path;
}

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
