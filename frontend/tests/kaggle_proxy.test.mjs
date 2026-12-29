import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { explainFetchError } from "../proxy_utils.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FRONTEND_DIR = path.resolve(__dirname, "..");
const ROOT = path.resolve(FRONTEND_DIR, "..");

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

test("Pre-configured remote AI worker forwards bearer auth, isolates concurrent uploads, and queues concurrent jobs", async () => {
  const calls = [];
  const authHeaders = [];
  const mockMatch = JSON.parse(fs.readFileSync(path.join(ROOT, "fixtures", "mock_match.json"), "utf-8"));
  const remotePort = 3489;
  const localPort = 3490;
  const unconfiguredPort = 3491;
  const outRoot = path.join(ROOT, "out");
  fs.mkdirSync(outRoot, { recursive: true });
  const uploadDir = fs.mkdtempSync(path.join(outRoot, "test_worker_queue_"));
  const tmpStorage = path.join(uploadDir, "storage");
  const remoteBrowserVideo = fs.readFileSync(path.join(ROOT, "fixtures", "clips", "synthetic_dev_03.mp4"));
  let remoteDownloadStatus = 200;
  let remoteJobSeq = 0;

  const remoteServer = http.createServer(async (req, res) => {
    const u = new URL(req.url, `http://127.0.0.1:${remotePort}`);
    calls.push(`${req.method} ${u.pathname}`);
    authHeaders.push(req.headers["authorization"] || "");
    if (req.headers["authorization"] !== "Bearer test-secret-token") {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: false, error: "Unauthorized" }));
      return;
    }
    if (u.pathname === "/uploaded_input.mp4") {
      res.writeHead(remoteDownloadStatus, { "Content-Type": "video/mp4" });
      res.end(remoteBrowserVideo);
      return;
    }
    if (u.pathname === "/api/system-status") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, ready: true, mode: "local", queue_depth: 0 }));
      return;
    }
    if (u.pathname === "/api/upload-video") {
      for await (const _c of req) { /* consume */ }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          ok: true,
          draft_id: "remote_draft_1",
          width: 886,
          height: 1920,
          fps: 30,
          frames: 450,
          durationSec: 15,
          transcoded: false,
          video_version: "remote-small",
          codec: "h264",
          calib_points: mockMatch.court.calib_points,
          fallback_manual: false,
          best_frame_idx: 12,
          initial_players: [],
        })
      );
      return;
    }
    if (u.pathname === "/api/upload-chunk") {
      for await (const _c of req) { /* consume chunk */ }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
      return;
    }
    if (u.pathname === "/api/upload-complete") {
      res.writeHead(202, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, id: "chk_test", status: "RUNNING" }));
      return;
    }
    if (u.pathname === "/api/upload-status") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          ok: true,
          id: "chk_test",
          status: "COMPLETED",
          progress: 100,
          result: {
            ok: true,
            draft_id: "remote_draft_chunk",
            width: 886,
            height: 1920,
            fps: 30,
            frames: 450,
            durationSec: 15,
            transcoded: true,
            video_version: "remote-chunk",
            codec: "h264",
            calib_points: mockMatch.court.calib_points,
            fallback_manual: false,
            best_frame_idx: 12,
            initial_players: [],
          },
        })
      );
      return;
    }
    if (u.pathname === "/api/process") {
      remoteJobSeq += 1;
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, job_id: `rjob_${remoteJobSeq}`, status: "PROCESSING" }));
      return;
    }
    if (u.pathname === "/api/process-status") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ status: "COMPLETED", progress: 100, message: "Hoàn tất", match: mockMatch }));
      return;
    }
    res.writeHead(404);
    res.end(JSON.stringify({ error: "not found" }));
  });

  await new Promise((resolve) => remoteServer.listen(remotePort, "127.0.0.1", resolve));

  const unconfiguredSrv = spawn(process.execPath, ["server.mjs"], {
    cwd: FRONTEND_DIR,
    env: {
      ...process.env,
      PORT: String(unconfiguredPort),
      STORAGE_DIR: path.join(uploadDir, "unconf_storage"),
      BADMINTON_OUT_DIR: path.join(uploadDir, "unconf_out"),
      AI_WORKER_MODE: "remote",
      AI_WORKER_URL: "",
      KAGGLE_REMOTE_URL: "",
    },
    stdio: "ignore",
  });

  const localSrv = spawn(process.execPath, ["server.mjs"], {
    cwd: FRONTEND_DIR,
    env: {
      ...process.env,
      PORT: String(localPort),
      STORAGE_DIR: tmpStorage,
      BADMINTON_OUT_DIR: uploadDir,
      AI_WORKER_MODE: "remote",
      AI_WORKER_URL: `http://127.0.0.1:${remotePort}`,
      AI_WORKER_TOKEN: "test-secret-token",
    },
    stdio: ["ignore", "ignore", "pipe"],
  });
  let serverErrors = "";
  localSrv.stderr.setEncoding("utf-8");
  localSrv.stderr.on("data", (data) => {
    serverErrors += data;
  });

  try {
    const unconfBase = `http://127.0.0.1:${unconfiguredPort}`;
    const base = `http://127.0.0.1:${localPort}`;
    await Promise.all([waitForServer(`${unconfBase}/api/system-status`), waitForServer(`${base}/api/system-status`)]);

    // 1. Remote-only mode without AI_WORKER_URL blocks with 503 and system-status shows ready: false
    const stUnconf = await (await fetch(`${unconfBase}/api/system-status`)).json();
    assert.equal(stUnconf.ready, false);
    const blockedUp = await fetch(`${unconfBase}/api/upload-video?ext=.mp4`, { method: "POST", body: remoteBrowserVideo });
    assert.equal(blockedUp.status, 503);

    // 2. Public POST /api/kaggle-config mutation is disabled (410)
    const cfgMut = await fetch(`${base}/api/kaggle-config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: "https://evil.example.com" }),
    });
    assert.equal(cfgMut.status, 410);

    const sysSt = await (await fetch(`${base}/api/system-status`)).json();
    assert.equal(sysSt.ok, true);
    assert.equal(sysSt.ready, true);
    assert.equal(sysSt.mode, "remote");

    // 3. Upload two videos (direct + chunked) concurrently without HTTP 409 or file overwrite
    const sampleClip = fs.readFileSync(path.join(ROOT, "fixtures", "clips", "synthetic_dev_02.mp4"));
    const upRes = await fetch(`${base}/api/upload-video?ext=.mp4`, { method: "POST", body: sampleClip });
    assert.equal(upRes.status, 200);
    const upJson = await upRes.json();
    assert.equal(upJson.executed_on, "remote");
    assert.ok(upJson.draft_id);
    assert.ok(upJson.video_version);

    // Second upload via chunked endpoint happens while job #1 starts
    const procRes1 = await fetch(`${base}/api/process`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: "doubles",
        title: "Trận 1",
        draft_id: upJson.draft_id,
        video_version: upJson.video_version,
        calib_points: mockMatch.court.calib_points,
      }),
    });
    assert.equal(procRes1.status, 200);
    const proc1 = await procRes1.json();
    assert.ok(proc1.job_id);

    const halfA = sampleClip.subarray(0, Math.floor(sampleClip.length / 2));
    const halfB = sampleClip.subarray(Math.floor(sampleClip.length / 2));
    const [c1, c2] = await Promise.all([
      fetch(`${base}/api/upload-chunk?id=chk_test&index=0&total=2&ext=.mp4`, { method: "POST", body: halfA }),
      fetch(`${base}/api/upload-chunk?id=chk_test&index=1&total=2&ext=.mp4`, { method: "POST", body: halfB }),
    ]);
    assert.equal(c1.status, 200);
    assert.equal(c2.status, 200);

    const compRes = await fetch(`${base}/api/upload-complete`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: "chk_test", total: 2, ext: ".mp4", mode: "doubles" }),
    });
    assert.equal(compRes.status, 202);

    let chunkDone = null;
    for (let i = 0; i < 20; i++) {
      await new Promise((r) => setTimeout(r, 200));
      const sJson = await (await fetch(`${base}/api/upload-status?id=chk_test`)).json();
      if (sJson.status === "COMPLETED") {
        chunkDone = sJson;
        break;
      }
      assert.notEqual(sJson.status, "FAILED", `Chunked upload failed: ${sJson.error}`);
    }
    assert.ok(chunkDone?.result?.draft_id);
    assert.notEqual(chunkDone.result.draft_id, upJson.draft_id);

    // Draft #1 playback URL remains intact after Draft #2 transcoded upload!
    const draft1Playback = await fetch(new URL(upJson.videoUrl, base));
    assert.equal(draft1Playback.status, 200);
    assert.deepEqual(Buffer.from(await draft1Playback.arrayBuffer()), sampleClip);

    const draft2Playback = await fetch(new URL(chunkDone.result.videoUrl, base));
    assert.equal(draft2Playback.status, 200);
    assert.deepEqual(Buffer.from(await draft2Playback.arrayBuffer()), remoteBrowserVideo);

    // 4. Enqueue a second analysis job concurrently -> queues cleanly with no 409
    const procRes2 = await fetch(`${base}/api/process`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: "doubles",
        title: "Trận 2",
        draft_id: chunkDone.result.draft_id,
        video_version: chunkDone.result.video_version,
        calib_points: mockMatch.court.calib_points,
      }),
    });
    assert.equal(procRes2.status, 200);
    const proc2 = await procRes2.json();
    assert.ok(proc2.job_id);
    assert.notEqual(proc2.job_id, proc1.job_id);

    // Poll both jobs to completion
    const waitJob = async (jid) => {
      for (let i = 0; i < 30; i++) {
        const st = await (await fetch(`${base}/api/process-status?job_id=${encodeURIComponent(jid)}`)).json();
        if (st.status === "COMPLETED") return st;
        assert.notEqual(st.status, "FAILED", `Job ${jid} failed: ${st.error}`);
        await new Promise((r) => setTimeout(r, 200));
      }
      throw new Error(`Job ${jid} did not complete in time\n${serverErrors}`);
    };
    const [done1, done2] = await Promise.all([waitJob(proc1.job_id), waitJob(proc2.job_id)]);
    assert.ok(done1.session_id);
    assert.ok(done2.session_id);
    assert.notEqual(done1.session_id, done2.session_id);
    assert.ok(authHeaders.every((h) => h === "Bearer test-secret-token"));
    assert.ok(calls.includes("POST /api/upload-video"));
    assert.ok(calls.includes("POST /api/process"));

    // 5. Failed transcoded download keeps earlier drafts intact
    remoteDownloadStatus = 503;
    await fetch(`${base}/api/upload-chunk?id=chk_failed&index=0&total=1&ext=.mp4`, {
      method: "POST",
      body: sampleClip,
    });
    const failedComplete = await fetch(`${base}/api/upload-complete`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: "chk_failed", total: 1, ext: ".mp4" }),
    });
    assert.equal(failedComplete.status, 202);
    let failedState;
    for (let i = 0; i < 15; i++) {
      failedState = await (await fetch(`${base}/api/upload-status?id=chk_failed`)).json();
      if (failedState.status !== "RUNNING") break;
      await new Promise((r) => setTimeout(r, 200));
    }
    assert.equal(failedState.status, "FAILED");
  } finally {
    localSrv.kill();
    unconfiguredSrv.kill();
    remoteServer.close();
    const resolvedUploadDir = fs.realpathSync(uploadDir);
    assert.equal(path.dirname(resolvedUploadDir), fs.realpathSync(outRoot));
    fs.rmSync(resolvedUploadDir, { recursive: true, force: true });
  }
});

test("explainFetchError distinguishes TLS, DNS, and timeout errors cleanly without infrastructure jargon", () => {
  const tlsErr = new Error("fetch failed", { cause: { code: "UNABLE_TO_VERIFY_LEAF_SIGNATURE" } });
  const tlsMsg = explainFetchError(tlsErr);
  assert.doesNotMatch(tlsMsg, /Kaggle|Cell 4|1016/i);
  assert.match(tlsMsg, /bảo mật/i);

  const dnsErr = new Error("fetch failed", { cause: { code: "ENOTFOUND" } });
  const dnsMsg = explainFetchError(dnsErr);
  assert.doesNotMatch(dnsMsg, /Kaggle|Cell 4/i);
  assert.match(dnsMsg, /kết nối/i);

  const toErr = new Error("fetch failed", { cause: { code: "ETIMEDOUT" } });
  const toMsg = explainFetchError(toErr);
  assert.doesNotMatch(toMsg, /Kaggle|Cell 4/i);
  assert.match(toMsg, /quá lâu/i);
});
