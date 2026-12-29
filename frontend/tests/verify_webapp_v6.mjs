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

async function waitForServer(url, timeoutMs = 10000) {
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
  const port = 3471;
  const tmpStorage = path.join(ROOT, "out", "test_v6_storage");
  fs.rmSync(tmpStorage, { recursive: true, force: true });
  fs.mkdirSync(tmpStorage, { recursive: true });

  const server = spawn(process.execPath, ["server.mjs"], {
    cwd: path.resolve(__dirname, ".."),
    env: {
      ...process.env,
      PORT: String(port),
      STORAGE_DIR: tmpStorage,
      KAGGLE_CFG_PATH: path.join(tmpStorage, "kaggle_config.json"),
    },
    stdio: "ignore",
  });

  try {
    const baseUrl = `http://127.0.0.1:${port}`;
    await waitForServer(`${baseUrl}/api/match`);

    // Seed 2 sessions from fixtures/mock_match.json for History, Compare & PDF E2E checks
    const mockDoc = JSON.parse(fs.readFileSync(path.join(ROOT, "fixtures", "mock_match.json"), "utf-8"));
    const s1Res = await fetch(`${baseUrl}/api/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: "e2e_sess_1",
        title: "Buổi tập sáng Thứ 3",
        notes: "Kiểm thử giao diện v6",
        match: mockDoc,
      }),
    });
    assert.equal(s1Res.status, 200);

    const mockDoc2 = structuredClone(mockDoc);
    mockDoc2.match_id = "e2e_match_2";
    mockDoc2.shots = mockDoc2.shots.slice(0, 8);
    mockDoc2.summary.p1.total_distance_m = 48.5;
    const s2Res = await fetch(`${baseUrl}/api/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: "e2e_sess_2",
        title: "Buổi tập tối Thứ 6",
        notes: "Trận đối kháng",
        match: mockDoc2,
      }),
    });
    assert.equal(s2Res.status, 200);

    const browser = await chromium.launch({
      executablePath: findBrowser(),
      headless: true,
    });

    const pageErrors = [];
    const context = await browser.newContext({
      viewport: { width: 390, height: 844 },
      deviceScaleFactor: 2,
    });
    const page = await context.newPage();
    page.on("pageerror", (err) => pageErrors.push(String(err)));

    // 1. Default empty state at 390x844 (single upload area & clean copy)
    await page.goto(baseUrl, { waitUntil: "networkidle" });
    const emptyVisible = await page.$eval("#empty-stage-overlay", (el) => getComputedStyle(el).display !== "none");
    assert.equal(emptyVisible, true, "Empty state should show when no video is active");

    const fileInputCount = await page.locator("#video-file-input").count();
    assert.equal(fileInputCount, 1, "Must have exactly ONE #video-file-input upload element");
    const uploadDropzoneText = await page.$eval("#empty-stage-overlay", (el) => el.textContent || "");
    assert.ok(uploadDropzoneText.includes("Tải video"), "Empty stage overlay should hold the upload trigger");
    const setupDropzoneExists = await page.locator('label[for="video-file-input"]:has-text("Chọn file video")').count();
    assert.equal(setupDropzoneExists, 0, "SetupPanel must not render a second large upload dropzone");

    const visibleCopy = await page.evaluate(() => document.body.innerText);
    for (const forbidden of [
      "YOLO",
      "TrackNet",
      "Homography",
      "mô hình AI",
      "Kaggle",
      "Cloudflare",
      "Cell 4",
      "frame_idx",
      "độ tin cậy",
      "Nhóm A",
      "Nhóm B",
      "CourtVision",
      "FPS",
    ]) {
      assert.equal(visibleCopy.includes(forbidden), false, `UI copy should not mention technical jargon: ${forbidden}`);
    }
    assert.equal(await page.locator("#kaggle-connect-card").count(), 0, "Kaggle card must not render");

    // Upload a clip with black intro frames to verify mid-video auto-seek & inline upload state
    const introVidPath = path.join(ROOT, "out", "test_intro_skip.mp4");
    if (fs.existsSync(introVidPath)) {
      await page.setInputFiles("#video-file-input", introVidPath);
      await page.waitForFunction(
        () => {
          const btn = document.getElementById("btn-process");
          const vid = document.getElementById("match-video");
          return btn && !btn.disabled && vid && vid.currentTime > 0.3;
        },
        { timeout: 45000 }
      );
      const vidTime = await page.$eval("#match-video", (v) => v.currentTime);
      assert.ok(vidTime > 0.3, `Expected auto-seek past intro frames, got currentTime=${vidTime}`);
      await page.screenshot({ path: path.join(ROOT, "out", "v6_after_intro_upload_390x844.png") });
    }

    // 2. Navigate to History (390x844)
    await page.click("#nav-history");
    await page.waitForSelector("text=Buổi tập sáng Thứ 3");
    await page.waitForSelector("text=Buổi tập tối Thứ 6");
    await page.waitForSelector('img[src*="/thumb.jpg"]');
    const thumbOk = await page.evaluate(() => {
      const imgs = [...document.querySelectorAll('img[src*="/thumb.jpg"]')];
      return imgs.length >= 2 && imgs.every((img) => img.complete && img.naturalWidth > 0);
    });
    assert.equal(thumbOk, true, "History session cards must display loaded thumbnails");
    await page.screenshot({ path: path.join(ROOT, "out", "v6_history_390x844.png") });

    // Select both sessions and go to Compare
    const checkboxes = await page.locator('input[type="checkbox"]').all();
    assert.ok(checkboxes.length >= 2, "Expected at least 2 session checkboxes");
    await checkboxes[0].check();
    await checkboxes[1].check();
    await page.click('button:has-text("So sánh (2 buổi)")');
    await page.waitForSelector("table");

    // 3. Open session #1 in Workspace at 390x844 & 1440x900
    await page.goto(`${baseUrl}/?session=e2e_sess_1&tab=summary`, { waitUntil: "networkidle" });
    await page.waitForSelector("#heatmap-canvas");
    await page.waitForSelector(".recharts-wrapper");
    await page.waitForSelector("#shots-list");
    await page.waitForSelector("#yt-controls-bar");
    await page.waitForSelector("#btn-yt-settings");
    await page.waitForSelector("#btn-fullscreen");
    await page.waitForSelector("#btn-download-video");
    assert.equal(await page.locator("#btn-score-a").count(), 0, "Score buttons must be removed");
    assert.equal(await page.locator("#score-display").count(), 0, "Score display must be removed");
    const wsText = await page.evaluate(() => document.body.innerText);
    for (const pName of ["A1", "A2", "B1", "B2"]) {
      assert.ok(wsText.includes(pName), `Expected default player name ${pName} in workspace`);
    }
    assert.equal(wsText.includes("Tỷ số & Chuỗi điểm"), false, "Score KPI must be removed");
    // Open YouTube settings popover and verify layer toggles
    await page.click("#btn-yt-settings");
    await page.waitForTimeout(150);
    // Verify Shot Log filter select and no technical jargon on workspace
    assert.equal(await page.locator("#debug-frame").count(), 0, "Debug frame readout must not render");
    for (const forbidden of ["Kaggle", "frame_idx", "độ tin cậy", "Nhóm A", "Nhóm B", "CourtVision", "FPS"]) {
      assert.equal(wsText.includes(forbidden), false, `Workspace copy should not mention: ${forbidden}`);
    }
    await page.selectOption('select[aria-label="Lọc loại cú đánh"]', "Smash");
    await page.waitForTimeout(150);
    await page.selectOption('select[aria-label="Lọc loại cú đánh"]', "all");
    await page.screenshot({ path: path.join(ROOT, "out", "v6_workspace_390x844.png") });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(ROOT, "out", "v6_workspace_1440x900.png") });

    // Compare view at 1440x900
    await page.goto(`${baseUrl}/?view=compare&ids=e2e_sess_1,e2e_sess_2`, { waitUntil: "networkidle" });
    await page.waitForSelector(".recharts-wrapper");
    await page.screenshot({ path: path.join(ROOT, "out", "v6_compare_1440x900.png") });

    // 4. Report view & Real PDF generation
    await page.goto(`${baseUrl}/?report=1&session=e2e_sess_1&print=1`, { waitUntil: "networkidle" });
    await page.waitForSelector('[data-report-ready="true"]');
    await page.waitForSelector(".recharts-wrapper");
    await page.screenshot({ path: path.join(ROOT, "out", "v6_report_a4.png"), fullPage: true });

    const pdfGenRes = await fetch(`${baseUrl}/api/sessions/e2e_sess_1/report/pdf`, { method: "POST" });
    assert.equal(pdfGenRes.status, 200);
    const pdfMeta = await pdfGenRes.json();
    assert.equal(pdfMeta.ok, true);
    assert.ok(pdfMeta.size_bytes > 10000, `Expected PDF > 10KB, got ${pdfMeta.size_bytes}`);

    const pdfBinRes = await fetch(`${baseUrl}${pdfMeta.pdf_url}`);
    assert.equal(pdfBinRes.status, 200);
    assert.equal(pdfBinRes.headers.get("content-type"), "application/pdf");
    const pdfBuf = Buffer.from(await pdfBinRes.arrayBuffer());
    assert.equal(pdfBuf.subarray(0, 5).toString("ascii"), "%PDF-");

    assert.equal(pageErrors.length, 0, `Unexpected page errors: ${pageErrors.join("; ")}`);
    console.log(`WEBAPP_V6_OK: pdf_bytes=${pdfMeta.size_bytes}, screenshots saved to out/v6_*.png`);

    await browser.close();
  } finally {
    server.kill();
    fs.rmSync(tmpStorage, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
