// Run with: cd harness && npm test
//
// Only the URL a tab opens is covered here. Opening a real tab needs a
// downloaded Chromium, so that path is exercised by running an experiment.
import assert from "node:assert/strict";
import { test } from "node:test";

import { tabURL } from "./tabs";

test("a tab is labelled in the URL, so the coordinator's logs name it", () => {
  assert.equal(tabURL("http://127.0.0.1:8080", "tab-3", 0), "http://127.0.0.1:8080/?worker=tab-3");
});

test("a slowed tab carries its per-step delay", () => {
  assert.equal(tabURL("http://127.0.0.1:8080", "tab-1", 90), "http://127.0.0.1:8080/?worker=tab-1&slow=90");
});

test("a tab at full speed has no slow parameter at all", () => {
  assert.ok(!tabURL("http://127.0.0.1:8080", "tab-1", 0).includes("slow"));
});
