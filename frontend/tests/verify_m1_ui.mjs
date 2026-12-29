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
  const calibOnly = process.argv.includes("--calib-only");
  const assignOnly = process.argv.includes("--assign-only");
  const port = 3457;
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
    await page.waitForFunction(() => Boolean(window.__matchData && window.__addCalibPointPx), { timeout: 10000 });

    assert.equal(await page.locator("#kaggle-connect-card").count(), 0, "Kaggle config card must not appear on UI");
    assert.equal(await page.locator("#max-frames-select").count(), 0, "Duration selector must be removed from UI");

    if (!assignOnly) {
      // Zero-calibration UI check: no court calibration widgets and process button is enabled immediately
      assert.equal(await page.locator("#calib-banner").count(), 0, "Court calib banner must be removed");
      assert.equal(await page.locator("#btn-toggle-calib").count(), 0, "Court grid toggle must be removed");
      assert.equal(await page.locator("#btn-auto-calib").count(), 0, "Court reset button must be removed");
      assert.equal(await page.locator("#btn-clear-calib").count(), 0, "Court clear button must be removed");
      assert.equal(await page.isDisabled("#btn-process"), false, "Process button must be enabled without manual court calibration");

      const outDir = path.join(ROOT, "out");
      fs.mkdirSync(outDir, { recursive: true });
      await page.screenshot({ path: path.join(outDir, "calib_ui_390x844.png") });
      console.log("CALIB_UI_OK: zero-calibration setup ready");
    }

    if (!calibOnly) {
      // Task 1.4 player assignment UI check
      await page.evaluate(() => {
        window.__resetCalibValid();
        window.__assignPlayerTap(258, 1218, "Foam", "A");
        window.__assignPlayerTap(628, 1244, "Kotty", "A");
        window.__assignPlayerTap(312, 845, "Opp 1", "B");
        window.__assignPlayerTap(574, 830, "Opp 2", "B");
      });
      const assigned = await page.evaluate(() => window.__assignedPlayers);
      assert.equal(assigned.length, 4);
      const outDir = path.join(ROOT, "out");
      fs.mkdirSync(outDir, { recursive: true });
      await page.screenshot({ path: path.join(outDir, "assign_ui_390x844.png") });
      console.log(`ASSIGN_UI_OK: assigned=${assigned.length}`);

      const calibPoints = await page.evaluate(() => window.__calibState.points);
      await page.route("**/api/auto-setup", (route) => route.fulfill({ json: {
        ok: true,
        fallback_manual: false,
        calib_points: calibPoints,
        best_frame_idx: 15,
        anchor_frame_idx: 60,
        initial_players: assigned.map((player) => ({ ...player, click_px: player.px })),
      } }));
      await page.locator("#btn-auto-ai-setup").click();
      await page.waitForFunction(() => {
        const video = document.querySelector("#match-video");
        return !video.seeking && Math.abs(video.currentTime - 2) < 0.02;
      });
      await page.locator("#calib-canvas").scrollIntoViewIfNeeded();
      await page.screenshot({ path: path.join(outDir, "player_anchor_390x844.png") });

      await page.route("**/api/process", (route) => route.fulfill({ status: 422, json: {
        error: 'Traceback (most recent call last):\n  File "/kaggle/working/ai_core/pipeline.py", line 249\nValueError: unexpected model failure',
      } }));
      const request = page.waitForRequest((req) => new URL(req.url()).pathname === "/api/process");
      await page.locator("#btn-process").click();
      const payload = (await request).postDataJSON();
      assert.equal(payload.anchor_frame_idx, 60);
      assert.equal(payload.start_frame, 0);
      assert.equal(payload.max_frames, 0);
      await page.waitForFunction(() => document.querySelector("#upload-status")?.textContent.includes("Không thể phân tích video"));
      assert.doesNotMatch(await page.locator("#upload-status").textContent(), /Traceback|\/kaggle\//);

      let uploadHits = 0;
      await page.route("**/api/upload-video?*", async (route) => {
        uploadHits += 1;
        await route.fulfill({ status: 500, json: { error: "Should not upload over-duration video" } });
      });
      await page.evaluate(() => {
        window.__origMediaDurationDesc = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, "duration");
        Object.defineProperty(HTMLMediaElement.prototype, "duration", {
          configurable: true,
          get: () => 960,
        });
      });
      try {
        await page.locator("#video-file-input").setInputFiles(path.join(ROOT, "fixtures", "mock_video.webm"));
        await page.waitForFunction(() => document.querySelector("#upload-status")?.textContent.includes("Video vượt giới hạn 15 phút"));
        assert.equal(uploadHits, 0, "Over-duration video must be rejected before uploading");
        await page.locator("#upload-status").scrollIntoViewIfNeeded();
        await page.screenshot({ path: path.join(outDir, "upload_duration_limit_390x844.png") });
      } finally {
        await page.evaluate(() => {
          if (window.__origMediaDurationDesc) {
            Object.defineProperty(HTMLMediaElement.prototype, "duration", window.__origMediaDurationDesc);
            delete window.__origMediaDurationDesc;
          }
        });
      }

      await page.unroute("**/api/upload-video?*");
      await page.route("**/api/upload-video?*", (route) => route.fulfill({
        status: 422,
        json: { error: "PermissionError: Video dài 1020.0s vượt giới hạn 900.0s" },
      }));
      await page.locator("#video-file-input").setInputFiles(path.join(ROOT, "fixtures", "clips", "synthetic_dev_02.mp4"));
      await page.waitForFunction(() => document.querySelector("#upload-status")?.textContent.includes("Video vượt giới hạn 15 phút"));
      assert.doesNotMatch(await page.locator("#upload-status").textContent(), /PermissionError/);

      await page.unroute("**/api/upload-video?*");
      let finishUpload;
      const uploadWait = new Promise((resolve) => { finishUpload = resolve; });
      await page.route("**/api/upload-video?*", async (route) => {
        await uploadWait;
        await route.fulfill({ status: 422, json: { error: "ValueError: MEDIA_ERR\n  File /kaggle/worker.py" } });
      });
      await page.locator("#video-file-input").setInputFiles(path.join(ROOT, "fixtures", "clips", "synthetic_dev_02.mp4"));
      await page.getByRole("progressbar").waitFor();
      assert.equal(await page.getByRole("progressbar").count(), 1);
      assert.equal(await page.locator("#empty-stage-overlay").isVisible(), false);
      await page.locator("#upload-status").scrollIntoViewIfNeeded();
      await page.screenshot({ path: path.join(outDir, "workflow_loading_390x844.png") });
      finishUpload();
      await page.waitForFunction(() => document.querySelector("#upload-status")?.textContent.includes("Không đọc được video"));
      assert.doesNotMatch(await page.locator("#upload-status").textContent(), /MEDIA_ERR|\/kaggle\//);
      console.log("PLAYER_ANCHOR_OK: selected frame follows the named players");
    }

    await browser.close();
  } finally {
    server.kill();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
