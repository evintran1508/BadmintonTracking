import { chromium } from "playwright-core";
import { spawn } from "node:child_process";
import assert from "node:assert/strict";
import path from "node:path";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "../..");
const CHROME_PATHS = [
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
];

function findBrowser() {
  for (const p of CHROME_PATHS) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error("No local Chrome/Edge binary found");
}

async function waitForServer(url, timeoutMs = 8000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Server at ${url} did not start`);
}

async function main() {
  const port = 3469;
  const server = spawn(process.execPath, ["server.mjs"], {
    cwd: path.resolve(__dirname, ".."),
    env: { ...process.env, MOCK: "1", PORT: String(port) },
    stdio: "ignore",
  });

  try {
    const baseUrl = `http://127.0.0.1:${port}`;
    await waitForServer(`${baseUrl}/api/match`);

    const browser = await chromium.launch({
      executablePath: findBrowser(),
      headless: true,
    });
    const context = await browser.newContext({
      viewport: { width: 390, height: 844 },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();
    await page.goto(`${baseUrl}/?tab=setup`, { waitUntil: "networkidle" });

    page.on("console", (msg) => console.log(`[Browser Console] ${msg.text()}`));
    page.on("pageerror", (err) => console.error(`[Browser PageError] ${err}`));

    // Open Calibrate Mode
    await page.click("#btn-toggle-calib");
    await page.waitForTimeout(400);

    // Click "Tự động dò"
    await page.click("#btn-auto-ai-setup");

    // Wait for auto-setup request to finish and status text to update
    await page.waitForFunction(() => {
      const el = document.getElementById("calib-status");
      return el && (el.textContent.includes("Đã tự động canh") || el.textContent.includes("Đã đặt khung 6 điểm chuẩn"));
    }, { timeout: 45000 });

    const calibState = await page.evaluate(() => window.__calibState);
    assert.equal(calibState.points.length, 6, "Expected 6 calibration points after auto setup");

    const statusText = await page.$eval("#calib-status", (el) => el.textContent);
    console.log(`AUTO_CALIB_UI_OK: points=${calibState.points.length}, status="${statusText}"`);

    const outDir = path.join(ROOT, "out");
    fs.mkdirSync(outDir, { recursive: true });
    const screenshotPath = path.join(outDir, "calib_auto_ui_390x844.png");
    await page.screenshot({ path: screenshotPath });
    console.log(`Screenshot saved to ${screenshotPath}`);

    await browser.close();
  } finally {
    server.kill("SIGTERM");
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
