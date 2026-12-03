// A tab is a real Chromium tab in its own browser context, which is how a
// volunteer's browser joins the run: it loads the worker page the coordinator
// serves, and that page connects itself. Closing the context is a tab closing,
// the failure the whole project is about, so the harness needs nothing more
// than a context per tab to kill one.
import { chromium, type Browser, type BrowserContext } from "playwright";

export interface Tab {
  label: string;
  slowMs: number;
  close(): Promise<void>;
}

/**
 * Chromium with WebGPU enabled. Headless Chromium often cannot reach a real
 * GPU, in which case the worker falls back to WebGL and reports that to the
 * coordinator; pass headless: false to give it a real one. Either way the run's
 * backend is recorded, so a result is never read as a GPU result by mistake.
 */
export function launchBrowser(headless = true): Promise<Browser> {
  return chromium.launch({
    headless,
    args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan"],
  });
}

/** The worker page's URL for one tab. ?slow= is left off a tab at full speed. */
export function tabURL(base: string, label: string, slowMs: number): string {
  const url = new URL(base);
  url.searchParams.set("worker", label);
  if (slowMs > 0) url.searchParams.set("slow", String(slowMs));
  return url.toString();
}

/**
 * Opens one tab and waits for the page to load, not for it to join: joining is
 * the coordinator's to observe, and a tab that fails to join is a result, not
 * an error for the harness to hide.
 */
export async function openTab(browser: Browser, base: string, label: string, slowMs = 0): Promise<Tab> {
  const context = await browser.newContext();
  const page = await context.newPage();
  // The worker page logs to the console; keep it, prefixed, so a run's output
  // says which tab said what.
  page.on("console", (message) => console.log(`  [${label}] ${message.text()}`));
  page.on("pageerror", (err) => console.log(`  [${label}] page error: ${err.message}`));
  await page.goto(tabURL(base, label, slowMs), { waitUntil: "load" });
  return { label, slowMs, close: () => closeContext(context) };
}

async function closeContext(context: BrowserContext): Promise<void> {
  try {
    await context.close();
  } catch {
    // A context whose browser is already gone is already closed; killing tabs
    // is the normal case here, so this is never worth failing a run over.
  }
}
