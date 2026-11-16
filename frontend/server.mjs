import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const DIST_DIR = path.join(__dirname, "dist");
const PUBLIC_DIR = path.join(__dirname, "public");
const OUT_DIR = path.join(ROOT, "out");
const STORAGE_DIR = process.env.STORAGE_DIR ? path.resolve(process.env.STORAGE_DIR) : path.join(OUT_DIR, "storage");
const PORT = Number(process.env.PORT || 3000);
const PYTHON_BIN =
  process.env.PYTHON_BIN ||
  (process.platform === "win32"
    ? "python"
    : fs.existsSync("/opt/conda/bin/python")
      ? "/opt/conda/bin/python"
      : "python3");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
  ".webm": "video/webm",
  ".mp4": "video/mp4",
  ".mov": "video/quicktime",
  ".png": "image/png",
  ".pdf": "application/pdf",
};

let activeJob = {
  status: "IDLE",
  progress: 0,
  message: "",
  error: null,
  session_id: null,
};
let activeChildProcess = null;

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
  });
  res.end(body);
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      if (!body.trim()) return resolve({});
      try {
        resolve(JSON.parse(body));
      } catch (err) {
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

function serveFile(req, res, filePath, extraHeaders = {}) {
  if (!fs.existsSync(filePath)) {
    sendJson(res, 404, { ok: false, error: `Tệp không tồn tại: ${path.basename(filePath)}` });
    return;
  }
  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  const contentType = MIME[ext] || "application/octet-stream";

  if (req.headers.range && (ext === ".webm" || ext === ".mp4" || ext === ".mov")) {
    const parts = req.headers.range.replace(/bytes=/, "").split("-");
    const start = parseInt(parts[0], 10);
    const end = parts[1] ? parseInt(parts[1], 10) : stat.size - 1;
    res.writeHead(206, {
      "Content-Range": `bytes ${start}-${end}/${stat.size}`,
      "Accept-Ranges": "bytes",
      "Content-Length": end - start + 1,
      "Content-Type": contentType,
      ...extraHeaders,
    });
    fs.createReadStream(filePath, { start, end }).pipe(res);
    return;
  }

  const isVideo = ext === ".webm" || ext === ".mp4" || ext === ".mov";
  const isHashedAsset = filePath.includes(`${path.sep}assets${path.sep}`);
  res.writeHead(200, {
    "Content-Type": contentType,
    "Content-Length": stat.size,
    "Accept-Ranges": "bytes",
    "Cache-Control": isVideo
      ? "public, max-age=0"
      : isHashedAsset
        ? "public, max-age=31536000, immutable"
        : "no-store, no-cache, must-revalidate",
    ...extraHeaders,
  });
  fs.createReadStream(filePath).pipe(res);
}

function runSessionCli(args) {
  fs.mkdirSync(STORAGE_DIR, { recursive: true });
  const proc = spawnSync(PYTHON_BIN, ["-m", "backend.sessions", "--storage-dir", STORAGE_DIR, ...args], {
    cwd: ROOT,
    encoding: "utf-8",
  });
  if (proc.status !== 0) {
    const msg = (proc.stderr || proc.stdout || "Session store error").trim();
    throw new Error(msg);
  }
  return JSON.parse(proc.stdout.trim());
}

function runAutoSetupProbe(videoPath, mode = "doubles", customFrame = null, rawInputPath = null) {
  const customList = customFrame !== null ? `[${customFrame}]` : "None";
  const normBlock = rawInputPath
    ? `from ai_core.video_norm import ensure_browser_compatible_video
raw_p = pathlib.Path(r"${rawInputPath.replace(/\\/g, "\\\\")}")
norm_info = ensure_browser_compatible_video(raw_p, p, max_duration_sec=1800.0)`
    : `norm_info = {"transcoded": False, "codec": "h264"}`;
  const script = `
import json, pathlib, cv2, numpy as np
from ai_core.court import auto_detect_court_points, calibrate_court
from ai_core.players import (
    detect_players_yolo_frame,
    auto_init_players_from_detections,
    require_yolo_pose_model,
    filter_court_player_detections,
    select_best_seed_frame_dets,
)
p = pathlib.Path(r"${videoPath.replace(/\\/g, "\\\\")}")
${normBlock}
cap_chk = cv2.VideoCapture(str(p))
ok0, _ = cap_chk.read()
if not ok0 or cap_chk.get(cv2.CAP_PROP_FRAME_WIDTH) <= 0:
    cap_chk.release()
    raise ValueError("Video tải lên không đọc được khung hình hợp lệ")
cap_chk.release()
auto_c = auto_detect_court_points(p, mode="${mode}", custom_frames=${customList})
cal = calibrate_court(auto_c["calib_points"], mode="${mode}")
H = np.array(cal["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
ym = require_yolo_pose_model()
cap = cv2.VideoCapture(str(p))
fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
best_f = int(auto_c.get("best_frame_idx", 0))
offs = (-20, 0, 8, 16, 25, 35, 50, 70, 95)
player_sample_indices = sorted(list({
    max(0, min(n - 1, best_f + off)) if n > 0 else max(0, best_f + off)
    for off in offs
}))
sample_frames = []
for f_idx in player_sample_indices:
    if f_idx >= n and n > 0:
        continue
    if f_idx > 0 and n > f_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ok_f, fr = cap.read()
    if not ok_f or fr is None:
        continue
    dets = detect_players_yolo_frame(fr, ym)
    filt = filter_court_player_detections(dets, H, cal["dims_m"], vh, vw, mode="${mode}", margin_m=0.95)
    if filt:
        sample_frames.append(filt)
cap.release()
best_seed = select_best_seed_frame_dets(sample_frames, mode="${mode}", dims_m=cal["dims_m"]) if sample_frames else []
players_init = auto_init_players_from_detections(best_seed, mode="${mode}", dims_m=cal["dims_m"]) if best_seed else []
print(json.dumps({
    "ok": True,
    "width": vw,
    "height": vh,
    "fps": round(fps, 2),
    "frames": n,
    "durationSec": round(n / max(1.0, fps), 2),
    "transcoded": norm_info.get("transcoded", False),
    "codec": norm_info.get("codec", "h264"),
    "calib_points": auto_c["calib_points"],
    "fallback_manual": auto_c["fallback_manual"],
    "best_frame_idx": best_f,
    "detection_score": auto_c.get("detection_score", 0.0),
    "initial_players": players_init
}))
`;
  return spawnSync(PYTHON_BIN, ["-c", script], { cwd: ROOT, encoding: "utf-8" });
}

function getMockSessionRecord() {
  const mockMatchPath = path.join(ROOT, "fixtures", "mock_match.json");
  if (!fs.existsSync(mockMatchPath)) return null;
  const mockDoc = JSON.parse(fs.readFileSync(mockMatchPath, "utf-8"));
  const proc = spawnSync(
    PYTHON_BIN,
    [
      "-c",
      `import json, pathlib; from backend.analytics import compute_session_analytics; d=json.loads(pathlib.Path(r"${mockMatchPath.replace(/\\/g, "\\\\")}").read_text(encoding="utf-8")); print(json.dumps(compute_session_analytics(d), ensure_ascii=False))`,
    ],
    { cwd: ROOT, encoding: "utf-8" }
  );
  const summary = proc.status === 0 && proc.stdout ? JSON.parse(proc.stdout.trim()) : {};
  return {
    session_id: "mock_match_001",
    title: "Trận mẫu Mock (Đánh đôi)",
    notes: "Dữ liệu giả lập dùng cho kiểm thử giao diện (MOCK=1)",
    played_at: "2026-11-16T09:00:00Z",
    mode: mockDoc.court?.mode || "doubles",
    status: "COMPLETED",
    has_video: fs.existsSync(path.join(ROOT, "fixtures", "mock_video.webm")),
    summary,
    edits: {},
    has_pdf: false,
    is_mock: true,
    match: mockDoc,
  };
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://localhost:${PORT}`);

  // 1. Stream video upload directly to disk (with aliases /api/upload & /upload)
  if (
    (url.pathname === "/api/upload-video" || url.pathname === "/api/upload" || url.pathname === "/upload") &&
    req.method === "POST"
  ) {
    fs.mkdirSync(OUT_DIR, { recursive: true });
    const ext = (url.searchParams.get("ext") || ".mp4").replace(/[^a-zA-Z0-9.]/g, "");
    const rawVidPath = path.join(OUT_DIR, `uploaded_raw${ext.startsWith(".") ? ext : "." + ext}`);
    const latestLink = path.join(OUT_DIR, "uploaded_input.mp4");
    const ws = fs.createWriteStream(rawVidPath);
    let totalBytes = 0;
    let aborted = false;

    req.on("data", (chunk) => {
      totalBytes += chunk.length;
      if (totalBytes > 300 * 1024 * 1024 && !aborted) {
        aborted = true;
        ws.destroy();
        sendJson(res, 413, { error: "Video vượt quá giới hạn 300 MB" });
      }
    });
    req.pipe(ws);
    ws.on("finish", () => {
      if (aborted) return;
      const probe = runAutoSetupProbe(latestLink, "doubles", null, rawVidPath);
      if (probe.status !== 0 || !probe.stdout) {
        const errTail = (probe.stderr || "Lỗi kiểm tra video tải lên").trim().slice(-320);
        return sendJson(res, 422, { ok: false, error: errTail });
      }
      const lines = probe.stdout.trim().split(/\r?\n/);
      const meta = JSON.parse(lines[lines.length - 1]);
      sendJson(res, 200, {
        ok: true,
        videoUrl: `/uploaded_input.mp4?v=${Date.now()}`,
        sizeBytes: totalBytes,
        ...meta,
      });
    });
    ws.on("error", (err) => {
      if (!aborted) sendJson(res, 500, { error: String(err) });
    });
    return;
  }

  // 1b. On-demand Auto-Calibrate Court & Auto-Detect Players on active video
  if (url.pathname === "/api/auto-setup" && req.method === "POST") {
    try {
      const payload = await readJsonBody(req);
      const mode = payload.mode === "singles" ? "singles" : "doubles";
      const uploadedVid = path.join(OUT_DIR, "uploaded_input.mp4");
      const refVid = fs.existsSync(path.join(ROOT, "fixtures", "reference", "reference_match.mp4"))
        ? path.join(ROOT, "fixtures", "reference", "reference_match.mp4")
        : path.join(ROOT, "fixtures", "clips", "synthetic_dev_02.mp4");
      const videoToUse =
        payload.useUploadedVideo && fs.existsSync(uploadedVid)
          ? uploadedVid
          : fs.existsSync(uploadedVid)
            ? uploadedVid
            : refVid;
      const currentFrame =
        typeof payload.currentFrame === "number" && payload.currentFrame >= 0 ? Math.round(payload.currentFrame) : null;
      const probe = runAutoSetupProbe(videoToUse, mode, currentFrame);
      if (probe.status !== 0 || !probe.stdout) {
        const errTail = (probe.stderr || "Lỗi tự động canh sân & người").trim().slice(-320);
        return sendJson(res, 422, { ok: false, error: errTail });
      }
      const lines = probe.stdout.trim().split(/\r?\n/);
      return sendJson(res, 200, JSON.parse(lines[lines.length - 1]));
    } catch (err) {
      return sendJson(res, 500, { ok: false, error: String(err) });
    }
  }

  // 2. Start / cancel / poll analysis pipeline
  if (url.pathname === "/api/cancel-process" && req.method === "POST") {
    if (activeChildProcess && !activeChildProcess.killed) {
      activeJob.status = "CANCELLED";
      activeJob.message = "Đã hủy phân tích.";
      try {
        if (process.platform === "win32") {
          spawnSync("taskkill", ["/PID", String(activeChildProcess.pid), "/T", "/F"]);
        } else {
          activeChildProcess.kill("SIGTERM");
        }
      } catch {}
      activeChildProcess = null;
    }
    return sendJson(res, 200, { ok: true, status: "CANCELLED" });
  }

  if (url.pathname === "/api/process" && req.method === "POST") {
    try {
      const calibData = await readJsonBody(req);
      if (activeChildProcess && !activeChildProcess.killed) {
        try {
          if (process.platform === "win32") {
            spawnSync("taskkill", ["/PID", String(activeChildProcess.pid), "/T", "/F"]);
          } else {
            activeChildProcess.kill("SIGTERM");
          }
        } catch {}
        activeChildProcess = null;
      }

      fs.mkdirSync(OUT_DIR, { recursive: true });
      const calibPath = path.join(OUT_DIR, "uploaded_calib.json");
      const matchOutPath = path.join(OUT_DIR, "uploaded_match.json");
      const uploadedVid = path.join(OUT_DIR, "uploaded_input.mp4");
      const fallbackVid = path.join(ROOT, "fixtures", "clips", "synthetic_dev_02.mp4");
      const targetVid = fs.existsSync(uploadedVid) ? uploadedVid : fallbackVid;
      const maxFrames = calibData.max_frames !== undefined ? Number(calibData.max_frames) : 450;
      const startFrame = Math.max(0, Math.round(Number(calibData.start_frame) || 0));
      const sessionTitle = typeof calibData.title === "string" && calibData.title.trim() ? calibData.title.trim() : "";

      fs.writeFileSync(calibPath, JSON.stringify(calibData, null, 2), "utf-8");
      activeJob = {
        status: "PROCESSING",
        progress: 8,
        message: "Đang chuẩn bị dữ liệu sân...",
        error: null,
        session_id: null,
      };

      const child = spawn(
        PYTHON_BIN,
        [
          "-u",
          "-m",
          "ai_core.pipeline",
          "--video",
          targetVid,
          "--calib",
          calibPath,
          "--out",
          matchOutPath,
          "--player-stride",
          "2",
          "--max-frames",
          String(maxFrames),
          "--start-frame",
          String(startFrame),
        ],
        { cwd: ROOT }
      );
      activeChildProcess = child;

      let stderrBuf = "";
      let stdoutBuf = "";
      child.stdout.on("data", (d) => {
        const str = d.toString();
        process.stdout.write(str);
        stdoutBuf += str;
        const matches = [...stdoutBuf.matchAll(/PROGRESS:(\d+)/g)];
        if (matches.length > 0) {
          const pct = Number(matches[matches.length - 1][1]);
          if (activeJob.status === "PROCESSING" && pct >= activeJob.progress) {
            activeJob.progress = Math.min(99, pct);
          }
        }
        const statusMatches = [...stdoutBuf.matchAll(/STATUS:([^\r\n]+)/g)];
        if (statusMatches.length > 0) {
          activeJob.message = statusMatches[statusMatches.length - 1][1].trim();
        }
      });
      child.stderr.on("data", (d) => {
        const str = d.toString();
        process.stderr.write(str);
        stderrBuf += str;
      });
      child.on("close", (code) => {
        activeChildProcess = null;
        if (activeJob.status === "CANCELLED") return;
        if (code === 0 && fs.existsSync(matchOutPath)) {
          let savedId = null;
          try {
            const sessDirId = `sess_${Date.now().toString(36)}`;
            const sessVideoDest = path.join(STORAGE_DIR, sessDirId, "browser.mp4");
            fs.mkdirSync(path.dirname(sessVideoDest), { recursive: true });
            if (fs.existsSync(targetVid)) {
              fs.copyFileSync(targetVid, sessVideoDest);
            }
            const saveArgs = ["save", "--match-json", matchOutPath, "--session-id", sessDirId];
            if (fs.existsSync(sessVideoDest)) saveArgs.push("--video-path", sessVideoDest);
            if (sessionTitle) saveArgs.push("--title", sessionTitle);
            const saved = runSessionCli(saveArgs);
            savedId = saved.session_id;
          } catch (saveErr) {
            console.warn("Could not auto-save session:", saveErr.message);
          }
          activeJob = {
            status: "COMPLETED",
            progress: 100,
            message: "Hoàn tất phân tích!",
            error: null,
            session_id: savedId,
          };
        } else {
          activeJob = {
            status: "FAILED",
            progress: 0,
            message: "Lỗi phân tích video",
            error: stderrBuf.slice(-400) || `Exit code ${code}`,
            session_id: null,
          };
        }
      });

      return sendJson(res, 200, { ok: true, status: "PROCESSING" });
    } catch (err) {
      return sendJson(res, 500, { error: String(err) });
    }
  }

  if (url.pathname === "/api/process-status" && req.method === "GET") {
    const matchOutPath = path.join(OUT_DIR, "uploaded_match.json");
    if (activeJob.status === "COMPLETED" && fs.existsSync(matchOutPath)) {
      const matchJson = JSON.parse(fs.readFileSync(matchOutPath, "utf-8"));
      return sendJson(res, 200, { ...activeJob, match: matchJson });
    }
    return sendJson(res, 200, activeJob);
  }

  // 3. Multi-session History, Comparison, Manual Edits & PDF Export
  if (url.pathname === "/api/sessions" && req.method === "GET") {
    try {
      const mode = url.searchParams.get("mode");
      const q = url.searchParams.get("q");
      const args = ["list"];
      if (mode) args.push("--mode", mode);
      if (q) args.push("--q", q);
      const data = runSessionCli(args);
      if (process.env.MOCK === "1") {
        const mockRec = getMockSessionRecord();
        if (mockRec && !data.sessions.some((s) => s.session_id === mockRec.session_id)) {
          data.sessions = [mockRec, ...data.sessions];
        }
      }
      return sendJson(res, 200, data);
    } catch (err) {
      return sendJson(res, 500, { error: String(err) });
    }
  }

  if (url.pathname === "/api/sessions" && req.method === "POST") {
    try {
      const payload = await readJsonBody(req);
      if (!payload.match || typeof payload.match !== "object") {
        return sendJson(res, 422, { error: "Thiếu dữ liệu match hợp lệ" });
      }
      const tmpJson = path.join(OUT_DIR, `tmp_save_${Date.now()}.json`);
      fs.mkdirSync(OUT_DIR, { recursive: true });
      fs.writeFileSync(tmpJson, JSON.stringify(payload.match, null, 2), "utf-8");
      try {
        const args = ["save", "--match-json", tmpJson];
        if (payload.title) args.push("--title", String(payload.title));
        if (payload.notes) args.push("--notes", String(payload.notes));
        if (payload.session_id) args.push("--session-id", String(payload.session_id));
        const saved = runSessionCli(args);
        return sendJson(res, 200, saved);
      } finally {
        if (fs.existsSync(tmpJson)) fs.unlinkSync(tmpJson);
      }
    } catch (err) {
      return sendJson(res, 500, { error: String(err) });
    }
  }

  if (url.pathname === "/api/sessions/compare" && req.method === "GET") {
    const ids = url.searchParams.get("ids") || "";
    const idList = ids
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    if (idList.length < 2) {
      return sendJson(res, 422, { error: "Cần chọn ít nhất 2 buổi để so sánh" });
    }
    try {
      if (process.env.MOCK === "1" && idList.includes("mock_match_001")) {
        const mockRec = getMockSessionRecord();
        const nonMock = idList.filter((id) => id !== "mock_match_001");
        const realSessions = nonMock.length > 0 ? runSessionCli(["compare", "--ids", nonMock.join(",")]).sessions : [];
        const all = [mockRec, ...realSessions].map((item, idx) => ({
          session_id: item.session_id,
          title: item.title,
          played_at: item.played_at,
          mode: item.mode,
          score: item.summary?.score,
          duration_sec: item.summary?.duration_sec,
          rallies_count: item.summary?.rallies_count || 0,
          shots_count: item.summary?.shots_count || 0,
          avg_shots_per_rally: item.summary?.avg_shots_per_rally || 0,
          smash_count: item.summary?.smash_count || 0,
          max_smash_kmh: item.summary?.max_smash_kmh ?? null,
          total_distance_m: item.summary?.total_distance_m || 0,
          max_player_speed_mps: item.summary?.max_player_speed_mps || 0,
          attack_pct: item.summary?.attack_defense?.attack_pct ?? null,
          deltas: idx === 0 ? {} : item.deltas || {},
        }));
        return sendJson(res, 200, { sessions: all, count: all.length });
      }
      const data = runSessionCli(["compare", "--ids", idList.join(",")]);
      return sendJson(res, 200, data);
    } catch (err) {
      return sendJson(res, 404, { error: String(err) });
    }
  }

  const sessMatch = url.pathname.match(/^\/api\/sessions\/([^/]+)(\/match|\/video|\/report\/pdf|\/report\.pdf)?$/);
  if (sessMatch) {
    const sid = decodeURIComponent(sessMatch[1]);
    const sub = sessMatch[2] || "";

    if (sid === "mock_match_001" && process.env.MOCK === "1") {
      const mockRec = getMockSessionRecord();
      if (!mockRec) return sendJson(res, 404, { error: "Mock fixture missing" });
      if (sub === "" && req.method === "GET") return sendJson(res, 200, mockRec);
      if (sub === "/match" && req.method === "GET") return sendJson(res, 200, mockRec.match);
      if (sub === "/video" && req.method === "GET") {
        return serveFile(req, res, path.join(ROOT, "fixtures", "mock_video.webm"));
      }
    }

    if (sub === "" && req.method === "GET") {
      try {
        return sendJson(res, 200, runSessionCli(["get", sid]));
      } catch (err) {
        return sendJson(res, 404, { error: String(err) });
      }
    }

    if (sub === "" && req.method === "PATCH") {
      try {
        const patch = await readJsonBody(req);
        const updated = runSessionCli(["patch", sid, "--json", JSON.stringify(patch)]);
        return sendJson(res, 200, updated);
      } catch (err) {
        return sendJson(res, 404, { error: String(err) });
      }
    }

    if (sub === "" && req.method === "DELETE") {
      try {
        return sendJson(res, 200, runSessionCli(["delete", sid]));
      } catch (err) {
        return sendJson(res, 404, { error: String(err) });
      }
    }

    if (sub === "/match" && req.method === "GET") {
      try {
        const full = runSessionCli(["get", sid, "--with-match"]);
        return sendJson(res, 200, full.match);
      } catch (err) {
        return sendJson(res, 404, { error: String(err) });
      }
    }

    if (sub === "/video" && req.method === "GET") {
      const browserVid = path.join(STORAGE_DIR, sid, "browser.mp4");
      const inputVid = path.join(STORAGE_DIR, sid, "input.mp4");
      if (fs.existsSync(browserVid)) return serveFile(req, res, browserVid);
      if (fs.existsSync(inputVid)) return serveFile(req, res, inputVid);
      return sendJson(res, 404, { error: "Video không tồn tại cho buổi này" });
    }

    if ((sub === "/report/pdf" && req.method === "POST") || (sub === "/report.pdf" && req.method === "GET")) {
      try {
        const outPdf = path.join(STORAGE_DIR, sid, "report.pdf");
        const renderScript = path.join(__dirname, "scripts", "render_pdf.mjs");
        const targetUrl = `http://127.0.0.1:${PORT}/?report=1&session=${encodeURIComponent(sid)}&print=1`;
        const pdfProc = await new Promise((resolve, reject) => {
          const child = spawn(process.execPath, [renderScript, "--url", targetUrl, "--out", outPdf], {
            cwd: __dirname,
          });
          let stdout = "";
          let stderr = "";
          const timer = setTimeout(() => {
            try {
              child.kill("SIGTERM");
            } catch {}
            reject(new Error("Quá thời gian xuất PDF (45s)"));
          }, 45000);
          child.stdout.on("data", (d) => (stdout += d.toString()));
          child.stderr.on("data", (d) => (stderr += d.toString()));
          child.on("error", (e) => {
            clearTimeout(timer);
            reject(e);
          });
          child.on("close", (code) => {
            clearTimeout(timer);
            resolve({ status: code, stdout, stderr });
          });
        });
        if (pdfProc.status !== 0 || !fs.existsSync(outPdf)) {
          return sendJson(res, 500, {
            error: `Không xuất được PDF: ${(pdfProc.stderr || pdfProc.stdout || "").slice(-260)}`,
          });
        }
        if (sub === "/report/pdf") {
          return sendJson(res, 200, {
            ok: true,
            session_id: sid,
            pdf_url: `/api/sessions/${encodeURIComponent(sid)}/report.pdf`,
            size_bytes: fs.statSync(outPdf).size,
          });
        }
        return serveFile(req, res, outPdf, {
          "Content-Disposition": `attachment; filename="${sid}_report.pdf"`,
        });
      } catch (err) {
        return sendJson(res, 500, { error: String(err) });
      }
    }
  }

  // 4. Current active match / mock / delete
  if (url.pathname === "/uploaded_input.mp4") {
    return serveFile(req, res, path.join(OUT_DIR, "uploaded_input.mp4"));
  }

  if (url.pathname === "/api/match") {
    if (req.method === "DELETE") {
      try {
        for (const fname of ["uploaded_match.json", "uploaded_input.mp4", "uploaded_calib.json"]) {
          const p = path.join(OUT_DIR, fname);
          if (fs.existsSync(p)) fs.unlinkSync(p);
        }
      } catch {}
      activeJob = { status: "IDLE", progress: 0, message: "", error: null, session_id: null };
      return sendJson(res, 200, { deleted: true });
    }
    const sidParam = url.searchParams.get("session");
    if (sidParam) {
      if (sidParam === "mock_match_001" && process.env.MOCK === "1") {
        return serveFile(req, res, path.join(ROOT, "fixtures", "mock_match.json"));
      }
      try {
        const full = runSessionCli(["get", sidParam, "--with-match"]);
        return sendJson(res, 200, full.match);
      } catch (err) {
        return sendJson(res, 404, { error: String(err) });
      }
    }
    if (process.env.MOCK === "1") {
      return serveFile(req, res, path.join(ROOT, "fixtures", "mock_match.json"));
    }
    if (url.searchParams.get("load") === "last") {
      const uploadedMatch = path.join(OUT_DIR, "uploaded_match.json");
      const uploadedVid = path.join(OUT_DIR, "uploaded_input.mp4");
      if (fs.existsSync(uploadedMatch) && fs.existsSync(uploadedVid)) {
        return serveFile(req, res, uploadedMatch);
      }
    }
    return sendJson(res, 200, {
      empty: true,
      match_id: "empty",
      video: { width: 1280, height: 720, fps: 30, total_frames: 0, duration_sec: 0 },
      court: { mode: "doubles", dims_m: { width: 6.1, length: 13.4, net_y: 6.7 }, calib_points: [] },
      players: [],
      frames: [],
      shots: [],
      rallies: [],
      summary: {},
    });
  }

  if (url.pathname.startsWith("/api/")) {
    return sendJson(res, 404, { error: `API route not found: ${url.pathname}` });
  }

  if (url.pathname === "/mock_video.webm") {
    return serveFile(req, res, path.join(ROOT, "fixtures", "mock_video.webm"));
  }
  if (url.pathname === "/src/lib/projection.mjs") {
    return serveFile(req, res, path.join(__dirname, "src", "lib", "projection.mjs"));
  }

  // 5. Serve built React SPA (`frontend/dist`) with fallback to `frontend/public`
  const hasDist = fs.existsSync(path.join(DIST_DIR, "index.html"));
  const staticBase = hasDist ? DIST_DIR : PUBLIC_DIR;
  const rel = url.pathname === "/" ? "index.html" : url.pathname.replace(/^\/+/, "");
  const candidate = path.join(staticBase, rel);
  if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
    return serveFile(req, res, candidate);
  }
  const pubFallback = path.join(PUBLIC_DIR, rel);
  if (fs.existsSync(pubFallback) && fs.statSync(pubFallback).isFile()) {
    return serveFile(req, res, pubFallback);
  }
  return serveFile(req, res, path.join(staticBase, "index.html"));
});

server.listen(PORT, "0.0.0.0", () => {
  console.log(`Badminton AI Studio running on http://127.0.0.1:${PORT}`);
});
