import { chromium } from "playwright-core";
import path from "node:path";
import fs from "node:fs";
import assert from "node:assert/strict";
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
  throw new Error("No browser found");
}

async function main() {
  const browser = await chromium.launch({
    executablePath: findBrowser(),
    headless: true,
  });
  const context = await browser.newContext({
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 2,
  });
  const page = await context.newPage();
  page.on("console", (msg) => console.log(`[Browser Console] ${msg.text()}`));
  page.on("pageerror", (err) => console.error(`[Browser Error] ${err}`));

  console.log("1. Visiting http://127.0.0.1:3000...");
  await page.goto("http://127.0.0.1:3000", { waitUntil: "domcontentloaded" });
  await page.waitForTimeout(600);

  // Check 1: Empty state & single upload input by default
  const isEmptyVisible = await page.$eval("#empty-stage-overlay", (el) => getComputedStyle(el).display !== "none");
  assert.equal(isEmptyVisible, true, "Empty stage overlay should be visible by default");
  const fileInputCount = await page.locator("#video-file-input").count();
  assert.equal(fileInputCount, 1, "Must have exactly ONE #video-file-input upload element");

  const videoSrc = await page.$eval("#match-video", (v) => v.currentSrc || v.src || "");
  assert.equal(videoSrc, "", "No video should be preloaded by default");

  const isBtnProcessDisabled = await page.$eval("#btn-process", (b) => b.disabled);
  assert.equal(isBtnProcessDisabled, true, "#btn-process should be disabled when no video is loaded");

  const outDir = path.join(ROOT, "out");
  fs.mkdirSync(outDir, { recursive: true });
  const shotEmpty = path.join(outDir, "empty_initial_ui.png");
  await page.screenshot({ path: shotEmpty });
  console.log(`Saved empty state screenshot to ${shotEmpty}`);

  // Check 2: Upload video and auto-calibrate
  const sampleVideo = path.join(ROOT, "fixtures", "reference", "reference_match.mp4");
  console.log(`2. Uploading video ${sampleVideo}...`);
  if (!fs.existsSync(sampleVideo)) {
    throw new Error(`Sample video not found at ${sampleVideo}`);
  }

  await page.setInputFiles("#video-file-input", sampleVideo);

  console.log("3. Waiting for upload and auto court calibration...");
  // Wait until btnProcess becomes enabled and has highlight-ready class
  await page.waitForFunction(() => {
    const btn = document.getElementById("btn-process");
    return btn && !btn.disabled && btn.classList.contains("highlight-ready");
  }, { timeout: 45000 });

  const isEmptyHidden = await page.$eval("#empty-stage-overlay", (el) => getComputedStyle(el).display === "none");
  assert.equal(isEmptyHidden, true, "Empty stage overlay should be hidden after upload");

  const calibPointsCount = await page.evaluate(() => window.__calibState?.points?.length || 0);
  assert.equal(calibPointsCount, 6, "Should automatically detect 6 court calibration points");

  const assignedPlayersCount = await page.evaluate(() => window.__assignedPlayers?.length || 0);
  assert.equal(assignedPlayersCount, 4, "Should automatically detect 4 on-court players");

  const statusText = await page.$eval("#upload-status", (el) => el.textContent.trim());
  assert.ok(statusText.includes("canh sân"), `Status text should confirm auto calibration: ${statusText}`);

  const shotCalib = path.join(outDir, "after_auto_calib_ui.png");
  await page.screenshot({ path: shotCalib });
  console.log(`Saved auto-calibration verification screenshot to ${shotCalib}`);

  console.log("ALL EMPTY & AUTO-CALIBRATION CHECKS PASSED!");
  await browser.close();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
