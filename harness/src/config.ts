// An experiment config (experiments/configs/<E>.json) is a question plus the
// axes it varies. Expanding it gives one run per point on those axes, repeated
// once per seed, and each run gets its own coordinator and its own run folder.
import { readFile } from "node:fs/promises";

/** The coordinator's late-update strategies, spelled as its -strategy flag takes them. */
export const STRATEGIES = ["drop", "down-weight"] as const;
export type Strategy = (typeof STRATEGIES)[number];

export interface ExperimentConfig {
  id: string;
  question: string;
  /** Tab counts to try. */
  tabs: number[];
  /** Fractions of the pool killed per minute. */
  killRates: number[];
  epochs: number;
  /** How many times to repeat every combination. */
  seeds: number;
  /** Late-update strategies to compare; omitted leaves the coordinator's default. */
  strategies?: Strategy[];
  /** Fraction of tabs opened with a per-step delay. */
  slowFraction?: number;
  /** How many times slower those tabs should be. */
  slowFactor?: number;
}

/** Reads and validates one experiment config. */
export async function readConfig(path: string): Promise<ExperimentConfig> {
  return parseConfig(await readFile(path, "utf8"), path);
}

export function parseConfig(text: string, path: string): ExperimentConfig {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (err) {
    throw new Error(`${path}: ${err instanceof Error ? err.message : String(err)}`);
  }
  const cfg = raw as Partial<ExperimentConfig>;
  const where = (field: string) => `${path}: ${field}`;

  if (typeof cfg.id !== "string" || cfg.id === "") throw new Error(`${where("id")} must be a non-empty string`);
  if (typeof cfg.question !== "string") throw new Error(`${where("question")} must be a string`);
  const tabs = counts(cfg.tabs, where("tabs"));
  const killRates = fractions(cfg.killRates, where("killRates"));
  if (!Number.isInteger(cfg.epochs) || (cfg.epochs ?? 0) < 1) {
    throw new Error(`${where("epochs")} must be a whole number of at least 1`);
  }
  if (!Number.isInteger(cfg.seeds) || (cfg.seeds ?? 0) < 1) {
    throw new Error(`${where("seeds")} must be a whole number of at least 1`);
  }
  if (cfg.strategies !== undefined) {
    if (!Array.isArray(cfg.strategies) || cfg.strategies.length === 0) {
      throw new Error(`${where("strategies")} must be a non-empty array`);
    }
    for (const s of cfg.strategies) {
      if (!(STRATEGIES as readonly string[]).includes(s)) {
        throw new Error(`${where("strategies")} has ${JSON.stringify(s)}, want one of ${STRATEGIES.join(", ")}`);
      }
    }
  }
  const slowFraction = cfg.slowFraction ?? 0;
  if (!(slowFraction >= 0 && slowFraction <= 1)) throw new Error(`${where("slowFraction")} must be between 0 and 1`);
  const slowFactor = cfg.slowFactor ?? 1;
  if (!(slowFactor >= 1)) throw new Error(`${where("slowFactor")} must be at least 1`);

  return { ...(cfg as ExperimentConfig), tabs, killRates, slowFraction, slowFactor };
}

function counts(value: unknown, where: string): number[] {
  if (!Array.isArray(value) || value.length === 0) throw new Error(`${where} must be a non-empty array`);
  for (const n of value) {
    if (!Number.isInteger(n) || n < 1) throw new Error(`${where} has ${JSON.stringify(n)}, want a whole number above 0`);
  }
  return value as number[];
}

function fractions(value: unknown, where: string): number[] {
  if (!Array.isArray(value) || value.length === 0) throw new Error(`${where} must be a non-empty array`);
  for (const n of value) {
    if (typeof n !== "number" || !(n >= 0 && n <= 1)) {
      throw new Error(`${where} has ${JSON.stringify(n)}, want a number between 0 and 1`);
    }
  }
  return value as number[];
}
