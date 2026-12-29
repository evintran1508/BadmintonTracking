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
  const tmpOut = fs.mkdtempSync(path.join(ROOT, "out", "tmp_auto_calib_"));
  const server = spawn(process.execPath, ["server.mjs"], {
    cwd: path.resolve(__dirname, ".."),
    env: { ...process.env, PORT: String(port), BADMINTON_OUT_DIR: tmpOut, STORAGE_DIR: path.join(tmpOut, "storage"), KAGGLE_CFG_PATH: path.join(tmpOut, "kaggle_config.json") },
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
    await page.goto(baseUrl, { waitUntil: "networkidle" });

    page.on("console", (msg) => console.log(`[Browser Console] ${msg.text()}`));
    page.on("pageerror", (err) => console.error(`[Browser PageError] ${err}`));

    // Upload synthetic_dev_01.mp4 and wait for fast zero-calib player detection to finish
    await page.setInputFiles("#video-file-input", path.join(ROOT, "fixtures", "clips", "synthetic_dev_01.mp4"));
    await page.waitForFunction(() => {
      const btn = document.getElementById("btn-auto-ai-setup");
      const proc = document.getElementById("btn-process");
      return btn && !btn.disabled && proc && !proc.disabled;
    }, undefined, { timeout: 30000 });

    // Click "Nhận diện lại VĐV" to verify re-detection on demand
    await page.click("#btn-auto-ai-setup");

    try {
      await page.waitForFunction(() => {
        const el = document.getElementById("upload-status");
        return el && el.textContent.includes("Đã nhận diện");
      }, undefined, { timeout: 30000 });
    } catch (e) {
      const dbg = await page.evaluate(() => ({
        upload: document.getElementById("upload-status")?.textContent,
        players: window.__assignedPlayers?.length,
      }));
      console.error("DEBUG_TIMEOUT:", dbg);
      throw e;
    }

    const playerCount = await page.evaluate(() => window.__assignedPlayers?.length || 0);
    const statusText = await page.$eval("#upload-status", (el) => el.textContent);
    console.log(`AUTO_CALIB_UI_OK: players=${playerCount}, status="${statusText}"`);

    const outDir = path.join(ROOT, "out");
    fs.mkdirSync(outDir, { recursive: true });
    const screenshotPath = path.join(outDir, "calib_auto_ui_390x844.png");
    await page.screenshot({ path: screenshotPath });
    console.log(`Screenshot saved to ${screenshotPath}`);

    await browser.close();
  } finally {
    server.kill("SIGTERM");
    fs.rmSync(tmpOut, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
