// Chaos harness: the kill schedule and the slow model, which are what the
// experiments' numbers rest on.
//
// The design's kill rate is per minute: every 10 s each live tab is closed with
// probability p/6, so about p of the pool dies per minute, and a replacement
// opens 5 s later. A fraction of the tabs can be slowed to imitate a weak
// device.

import { fetchStatus, sleep, type Status } from "./coordinator";
import { openTab, type Tab } from "./tabs";

import type { Browser } from "playwright";

/** How often the kill schedule fires. The design's kill rate is per minute. */
const KILL_TICK_MS = 10_000;
/** A killed tab's replacement opens this long after it died. */
const REPLACE_AFTER_MS = 5_000;
/**
 * A slowed tab's delay is a multiple of one training step.
 *
 * shortcut: one step is taken as 30 ms, measured on the development machine
 * rather than per tab, so slowFactor is approximate; measure a tab's first
 * shard and derive its delay from that if E5 needs the factor to be exact.
 */
const STEP_MS = 30;
/** A single run's budget. Five epochs of twenty tabs is the slowest case. */
const RUN_TIMEOUT_MS = 45 * 60_000;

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
interface Slot {
  slowMs: number;
  tab: Tab | null;
  replacing: ReturnType<typeof setTimeout> | null;
}

/** Kills tabs on the schedule until stop() is called, counting the deaths. */
function startChaos(browser: Browser, url: string, slots: Slot[], killRate: number, label: () => string) {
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
        void openTab(browser, url, label(), slot.slowMs)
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


function describe(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}
