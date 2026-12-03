// Run with: cd harness && npm test
import assert from "node:assert/strict";
import { test } from "node:test";

import { parseConfig, type ExperimentConfig } from "./config";

const base: ExperimentConfig = {
  id: "E9",
  question: "does it expand?",
  tabs: [1],
  killRates: [0],
  epochs: 5,
  seeds: 1,
  slowFraction: 0,
  slowFactor: 1,
};

test("a broken config is refused, with the file and field named", () => {
  const cases: Array<[string, RegExp]> = [
    ["not json", /E\.json: /],
    [JSON.stringify({ ...base, id: "" }), /id must be a non-empty string/],
    [JSON.stringify({ ...base, tabs: [] }), /tabs must be a non-empty array/],
    [JSON.stringify({ ...base, tabs: [0] }), /tabs has 0/],
    [JSON.stringify({ ...base, killRates: [2] }), /killRates has 2/],
    [JSON.stringify({ ...base, epochs: 0 }), /epochs must be a whole number/],
    [JSON.stringify({ ...base, seeds: 1.5 }), /seeds must be a whole number/],
    [JSON.stringify({ ...base, strategies: ["median"] }), /strategies has "median"/],
    [JSON.stringify({ ...base, slowFraction: 1.5 }), /slowFraction must be between 0 and 1/],
    [JSON.stringify({ ...base, slowFactor: 0.5 }), /slowFactor must be at least 1/],
  ];
  for (const [text, message] of cases) {
    assert.throws(() => parseConfig(text, "E.json"), message, text.slice(0, 60));
  }
});
