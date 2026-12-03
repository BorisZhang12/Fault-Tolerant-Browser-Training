// Every run gets its own coordinator process, so it gets its own run folder,
// seed and strategy, and nothing carries over from the run before it. The
// harness starts one, waits for the epochs the run asks for, and stops it.
//
// The coordinator must already be built (`make coordinator`), and MNIST already
// downloaded (`make data`), both of which `make experiment` does first.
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
