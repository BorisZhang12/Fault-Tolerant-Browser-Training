// Chaos harness: run an experiment unattended and leave a run folder behind for
// every point it measures.
//
//	cd harness && npm run experiment -- --config ../experiments/configs/E3.json
//	                                    [--headed] [--port 8080]
//
// One run at a time: a coordinator of its own, a pool of Chromium tabs, and a
// kill schedule. Every 10 s each live tab is closed with probability p/6, so
// about p of the pool dies per minute, and a replacement opens 5 s later, which
// keeps the pool near N while membership keeps changing. A fraction of the
// tabs can be slowed to imitate a weak device.
//
// Nothing here measures anything: the coordinator's run log is the measurement,
// and experiments/plot.py reads it. The harness only has to make the failures
// happen and record what it did.
import { readConfig, expandRuns, type RunSpec } from "./config";
import {
  coordinatorArgs,
  DEFAULT_OPTIONS,
  fetchStatus,
  type Options,
  saveRunConfig,
  sleep,
  startCoordinator,
  type Status,
  waitForEpochs,
} from "./coordinator";
import { launchBrowser, openTab, type Tab } from "./tabs";
import { pathToFileURL } from "node:url";

import type { Browser } from "playwright";

/** How often the kill schedule fires. The design's kill rate is per minute. */
const KILL_TICK_MS = 10_000;
/** A killed tab's replacement opens this long after it died. */
export const REPLACE_AFTER_MS = 5_000;
/**
 * A slowed tab's delay is a multiple of one training step.
 *
 * shortcut: one step is taken as 30 ms, measured on the development machine
 * rather than per tab, so slowFactor is approximate; measure a tab's first
 * shard and derive its delay from that if E5 needs the factor to be exact.
 */
const STEP_MS = 30;
/**
 * A single run's budget, and only a guard against a hang: a run that overruns
 * it no longer takes the rest of the sweep down with it.
 *
 * The slowest case is no longer five epochs of twenty tabs, which is 25 rounds.
 * E2 runs twenty tabs for up to forty epochs and E3 to E5 run ten tabs for
 * twenty, which is 200 rounds either way, and twenty tabs sharing one GPU can
 * take well over ten seconds a round. At 45 minutes those runs would be cut off
 * mid-sweep and the charts would lose whole seeds.
 */
const RUN_TIMEOUT_MS = 120 * 60_000;

/** The chance one tab dies in one tick, from a rate given per minute. */
export function killProbability(ratePerMinute: number): number {
  return (ratePerMinute * KILL_TICK_MS) / 60_000;
}

/** The per-step delay that makes a tab slowFactor times slower. */
export function slowMsFor(slowFactor: number): number {
  return Math.round((slowFactor - 1) * STEP_MS);
}

/** How many of a pool's tabs are slowed. */
export function slowTabCount(tabs: number, slowFraction: number): number {
  return Math.round(tabs * slowFraction);
}

/**
 * One slot in the pool. A slot keeps its own speed, so replacing a slowed tab
 * leaves the slowed fraction of the pool where the experiment set it.
 */
export interface Slot {
  slowMs: number;
  tab: Tab | null;
  replacing: ReturnType<typeof setTimeout> | null;
}

/**
 * Kills tabs on the schedule until stop() is called, counting the deaths. The
 * caller supplies open, which is what lets this be tested on a fake clock
 * without a browser.
 */
export function startChaos(open: (slowMs: number) => Promise<Tab>, slots: Slot[], killRate: number) {
  const chance = killProbability(killRate);
  let deaths = 0;
  let stopped = false;

  const timer = setInterval(() => {
    for (const slot of slots) {
      if (slot.tab === null || Math.random() >= chance) continue;
      const dying = slot.tab;
      slot.tab = null;
      deaths++;
      console.log(`  killed ${dying.label}`);
      void dying.close();
      slot.replacing = setTimeout(() => {
        slot.replacing = null;
        if (stopped) return;
        void open(slot.slowMs)
          .then((tab) => {
            if (stopped) void tab.close();
            else slot.tab = tab;
          })
          .catch((err: unknown) => console.log(`  replacement tab failed: ${describe(err)}`));
      }, REPLACE_AFTER_MS);
    }
  }, KILL_TICK_MS);

  return {
    deaths: () => deaths,
    async stop() {
      stopped = true;
      clearInterval(timer);
      for (const slot of slots) {
        if (slot.replacing !== null) clearTimeout(slot.replacing);
        if (slot.tab !== null) await slot.tab.close();
        slot.replacing = null;
        slot.tab = null;
      }
    },
  };
}

/** Waits until the whole pool has joined, so no tab is killed before it trained. */
async function waitForPool(url: string, tabs: number, timeoutMs = 60_000): Promise<Status> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const status = await fetchStatus(url);
    if (status.workers.length >= tabs) return status;
    if (Date.now() >= deadline) {
      throw new Error(`only ${status.workers.length} of ${tabs} tabs joined within ${timeoutMs} ms`);
    }
    await sleep(500);
  }
}

/** Runs one point of an experiment and returns where its logs went. */
export async function executeRun(spec: RunSpec, browser: Browser, opts: Options, headless: boolean): Promise<void> {
  const slowTabs = slowTabCount(spec.tabs, spec.slowFraction);
  const slowMs = slowMsFor(spec.slowFactor);
  console.log(
    `\n${spec.runId}: ${spec.tabs} tabs, ${Math.round(100 * spec.killRate)}% killed per minute, ` +
      `${slowTabs} slowed by ${slowMs} ms per step, up to ${spec.epochs} epochs` +
      (spec.targetAccuracy === undefined ? "" : `, stopping at ${(100 * spec.targetAccuracy).toFixed(0)}%`) +
      (spec.strategy === undefined ? "" : `, ${spec.strategy}`),
  );

  const started = Date.now();
  const coordinator = await startCoordinator(spec, opts);
  // The coordinator's own stdout is not forwarded, so this is the only place a
  // run says where to watch it.
  console.log(`  watch it at ${coordinator.url}/dashboard/`);
  const backends = new Set<string>();
  let deaths = 0;
  let final: Status | null = null;

  try {
    let opened = 0;
    const nextLabel = () => `tab-${++opened}`;
    const slots: Slot[] = [];
    for (let i = 0; i < spec.tabs; i++) {
      const slot: Slot = { slowMs: i < slowTabs ? slowMs : 0, tab: null, replacing: null };
      slot.tab = await openTab(browser, coordinator.url, nextLabel(), slot.slowMs);
      slots.push(slot);
    }

    await waitForPool(coordinator.url, spec.tabs);
    const chaos = startChaos((slowMs) => openTab(browser, coordinator.url, nextLabel(), slowMs), slots, spec.killRate);
    try {
      final = await waitForEpochs(
        coordinator.url,
        { epochs: spec.epochs, accuracy: spec.targetAccuracy },
        (status) => {
          for (const worker of status.workers) backends.add(worker.backend);
          console.log(
            `  epoch ${status.epoch}/${spec.epochs}: accuracy ${(100 * status.accuracy).toFixed(2)}%, ` +
              `round ${status.round}, ${status.workers.length} tabs, ${chaos.deaths()} deaths, ` +
              `${((Date.now() - started) / 1000).toFixed(0)} s`,
          );
        },
        RUN_TIMEOUT_MS,
      );
    } finally {
      deaths = chaos.deaths();
      await chaos.stop();
    }
  } finally {
    // The run's own record, next to its logs, even if the run failed: a folder
    // that cannot say what produced it is not evidence of anything.
    await saveRunConfig(opts.runsDir, spec.runId, {
      run: spec,
      coordinator: coordinatorArgs(spec, opts).join(" "),
      headless,
      backends: [...backends].sort(),
      deaths,
      startedAt: new Date(started).toISOString(),
      elapsedSeconds: Math.round((Date.now() - started) / 1000),
      final,
    });
    await coordinator.stop();
  }

  console.log(
    `  done in ${Math.round((Date.now() - started) / 1000)} s: accuracy ` +
      `${(100 * (final?.accuracy ?? 0)).toFixed(2)}%, ${deaths} deaths, backend ${[...backends].join("+") || "unknown"}`,
  );
}

async function main(argv: string[]): Promise<void> {
  const configPath = flag(argv, "--config");
  if (configPath === undefined) throw new Error("usage: npm run experiment -- --config <config.json> [--headed] [--port N]");
  const headless = !argv.includes("--headed");
  const port = Number(flag(argv, "--port") ?? DEFAULT_OPTIONS.port);
  const opts: Options = { ...DEFAULT_OPTIONS, port };

  const cfg = await readConfig(configPath);
  const runs = expandRuns(cfg);
  console.log(`${cfg.id}: ${cfg.question}\n${runs.length} runs, ${headless ? "headless" : "headed"}`);

  const browser = await launchBrowser(headless);
  // A sweep is hours long and nobody is watching it, so one run that times out
  // or loses its coordinator must not throw away the runs still queued behind
  // it. Each failure is named and the sweep carries on; the run folder that
  // executeRun already wrote says how far the failed one got.
  const failed: string[] = [];
  try {
    for (const spec of runs) {
      try {
        await executeRun(spec, browser, opts, headless);
      } catch (err) {
        failed.push(spec.runId);
        console.log(`  FAILED ${spec.runId}: ${describe(err)}`);
      }
    }
  } finally {
    await browser.close();
  }
  console.log(`\n${cfg.id}: ${runs.length - failed.length} of ${runs.length} runs done; plot them with: make plots`);
  if (failed.length > 0) throw new Error(`${failed.length} runs failed: ${failed.join(", ")}`);
}

function flag(argv: string[], name: string): string | undefined {
  const at = argv.indexOf(name);
  return at === -1 ? undefined : argv[at + 1];
}

function describe(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

// The tests import the pure parts above, so only a direct run starts an experiment.
if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main(process.argv.slice(2)).catch((err: unknown) => {
    console.error(describe(err));
    process.exit(1);
  });
}
