import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FRONTEND_DIR = path.resolve(__dirname, "..");
const ROOT = path.resolve(FRONTEND_DIR, "..");

function findFfprobe() {
  const exe = process.platform === "win32" ? "ffprobe.exe" : "ffprobe";
  const toolsDir = path.join(ROOT, "tools", "ffmpeg");
  if (fs.existsSync(toolsDir)) {
    const stack = [toolsDir];
    while (stack.length > 0) {
      const dir = stack.pop();
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) stack.push(full);
        else if (entry.isFile() && entry.name.toLowerCase() === exe) return full;
      }
    }
  }
  return exe;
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

test("HUD video export endpoint renders browser-safe H.264 MP4 via shared canvas renderer", async () => {
  const port = 3495;
  const outRoot = path.join(ROOT, "out");
  fs.mkdirSync(outRoot, { recursive: true });
  const tmpOut = fs.mkdtempSync(path.join(outRoot, "test_hud_export_"));
  const srv = spawn(process.execPath, ["server.mjs"], {
    cwd: FRONTEND_DIR,
    env: {
      ...process.env,
      MOCK: "1",
      PORT: String(port),
      BADMINTON_OUT_DIR: tmpOut,
      STORAGE_DIR: path.join(tmpOut, "storage"),
    },
    stdio: "ignore",
  });

  try {
    const base = `http://127.0.0.1:${port}`;
    await waitForServer(`${base}/api/match`);

    const startRes = await fetch(`${base}/api/sessions/mock_match_001/export/video`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ layers: { topBar: true, footRings: true, lockOn: true, courtMap: true } }),
    });
    assert.ok([200, 202].includes(startRes.status));

    let statusJson = null;
    for (let i = 0; i < 60; i++) {
      await new Promise((r) => setTimeout(r, 500));
      const res = await fetch(`${base}/api/sessions/mock_match_001/export/video/status`);
      statusJson = await res.json();
      if (statusJson.status === "READY" || statusJson.status === "FAILED") break;
    }
    assert.equal(statusJson?.status, "READY", `Export failed: ${statusJson?.error}`);
    assert.ok(statusJson.size_bytes > 5000);

    const dlRes = await fetch(`${base}${statusJson.video_url}`);
    assert.equal(dlRes.status, 200);
    assert.match(dlRes.headers.get("content-disposition") || "", /attachment;/);
    const mp4Buf = Buffer.from(await dlRes.arrayBuffer());
    const exportedPath = path.join(tmpOut, "downloaded.mp4");
    fs.writeFileSync(exportedPath, mp4Buf);

    const probe = spawnSync(
      findFfprobe(),
      ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt,nb_frames", "-of", "json", exportedPath],
      { encoding: "utf-8" }
    );
    assert.equal(probe.status, 0, probe.stderr);
    const parsed = JSON.parse(probe.stdout);
    const stream = parsed.streams?.[0];
    assert.equal(stream?.codec_name, "h264");
    assert.equal(stream?.pix_fmt, "yuv420p");
    assert.equal(Number(stream?.nb_frames), 450);
  } finally {
    srv.kill("SIGTERM");
    fs.rmSync(tmpOut, { recursive: true, force: true });
  }
});
