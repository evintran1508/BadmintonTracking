import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { createInterface } from "node:readline";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";
import { buildWorkerHeaders, loadWorkerConfig, verifyWorkerRequestAuth } from "./aiWorkerClient.mjs";
import { explainFetchError } from "./proxy_utils.mjs";
import {
  ANCHOR_OUTSIDE_MESSAGE,
  MAX_UPLOAD_BYTES,
  MAX_VIDEO_DURATION_SEC,
  isAnchorOutsideRange,
  workflowErrorMessage,
} from "./workflow.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const DIST_DIR = path.join(__dirname, "dist");
const PUBLIC_DIR = path.join(__dirname, "public");
const OUT_DIR = process.env.BADMINTON_OUT_DIR ? path.resolve(process.env.BADMINTON_OUT_DIR) : path.join(ROOT, "out");
const STORAGE_DIR = process.env.STORAGE_DIR ? path.resolve(process.env.STORAGE_DIR) : path.join(OUT_DIR, "storage");
const DRAFTS_DIR = path.join(OUT_DIR, "drafts");
const JOBS_DIR = path.join(OUT_DIR, "jobs");
const PORT = Number(process.env.PORT || 3000);
const PYTHON_BIN =
  process.env.PYTHON_BIN ||
  (process.platform === "win32"
    ? "python"
    : fs.existsSync("/opt/conda/bin/python")
      ? "/opt/conda/bin/python"
      : "python3");
const PYTHON_ENV = { ...process.env, PYTHONIOENCODING: "utf-8" };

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
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".pdf": "application/pdf",
};

const CHUNK_SIZE_BYTES = 8 * 1024 * 1024;
const MAX_CHUNKS = Math.ceil(MAX_UPLOAD_BYTES / CHUNK_SIZE_BYTES);
const SETUP_TIMEOUT_MS = 5 * 60_000;
const UPLOAD_JOB_TTL_MS = 30 * 60_000;
const MAX_CONCURRENT_JOBS = Math.max(1, Number(process.env.AI_MAX_CONCURRENT_JOBS || 1));

const uploadJobs = new Map();
const exportJobs = new Map();
const draftStore = new Map();
const jobsMap = new Map();
const jobQueue = [];
let latestDraftId = null;
let latestJobId = null;
let runningJobCount = 0;

function pruneUploadJobs() {
  const cutoff = Date.now() - UPLOAD_JOB_TTL_MS;
  for (const [id, entry] of uploadJobs.entries()) {
    if ((entry.updatedAt || 0) < cutoff) uploadJobs.delete(id);
  }
}

function getDraftVideoPath(draftId) {
  if (draftId) {
    const clean = String(draftId).replace(/[^a-zA-Z0-9_-]/g, "");
    if (clean) return path.join(DRAFTS_DIR, clean, "input.mp4");
  }
  if (latestDraftId) {
    const p = path.join(DRAFTS_DIR, latestDraftId, "input.mp4");
    if (fs.existsSync(p)) return p;
  }
  return path.join(OUT_DIR, "uploaded_input.mp4");
}

function resolveActiveDraft(requestedDraftId) {
  if (requestedDraftId) {
    const clean = String(requestedDraftId).replace(/[^a-zA-Z0-9_-]/g, "");
    return { draftId: clean, videoPath: path.join(DRAFTS_DIR, clean, "input.mp4") };
  }
  if (latestDraftId) {
    const p = path.join(DRAFTS_DIR, latestDraftId, "input.mp4");
    if (fs.existsSync(p)) return { draftId: latestDraftId, videoPath: p };
  }
  return { draftId: null, videoPath: path.join(OUT_DIR, "uploaded_input.mp4") };
}

async function mergeChunksToFile(chunkDir, totalChunks, outFilePath) {
  fs.mkdirSync(path.dirname(outFilePath), { recursive: true });
  async function* chunks() {
    for (let i = 0; i < totalChunks; i++) yield* fs.createReadStream(path.join(chunkDir, `part_${i}`));
  }
  await pipeline(chunks(), fs.createWriteStream(outFilePath));
}

function videoFileKey(videoPath) {
  const { ino, size, mtimeNs, ctimeNs } = fs.statSync(videoPath, { bigint: true });
  return `${ino}:${size}:${mtimeNs}:${ctimeNs}`;
}

function playbackLocation(videoPath, draftId = null) {
  const video_version = videoFileKey(videoPath);
  const qs = new URLSearchParams();
  if (draftId) qs.set("draft", draftId);
  qs.set("version", video_version);
  return {
    draft_id: draftId || undefined,
    video_version,
    videoUrl: `/uploaded_input.mp4?${qs.toString()}`,
  };
}

function isCurrentVideo(videoPath, version) {
  return fs.existsSync(videoPath) && (version == null || version === videoFileKey(videoPath));
}

async function publishLocalDraftFile(sourcePath, draftId) {
  const draftPath = path.join(DRAFTS_DIR, draftId, "input.mp4");
  const latestLink = path.join(OUT_DIR, "uploaded_input.mp4");
  fs.mkdirSync(path.dirname(draftPath), { recursive: true });
  await fs.promises.rename(sourcePath, draftPath);
  try {
    await fs.promises.copyFile(draftPath, latestLink);
  } catch {}
  latestDraftId = draftId;
  return draftPath;
}

async function publishRemoteVideo(cfg, meta, rawPath, draftId) {
  const draftPath = path.join(DRAFTS_DIR, draftId, "input.mp4");
  const latestLink = path.join(OUT_DIR, "uploaded_input.mp4");
  fs.mkdirSync(path.dirname(draftPath), { recursive: true });
  if (!meta.transcoded) {
    await fs.promises.rename(rawPath, draftPath);
  } else {
    const convertedPath = `${rawPath}.browser.mp4`;
    const qs = new URLSearchParams();
    if (meta.draft_id) qs.set("draft", meta.draft_id);
    if (meta.video_version) qs.set("version", meta.video_version);
    const queryStr = qs.toString() ? `?${qs.toString()}` : "";
    const response = await fetch(`${cfg.url}/uploaded_input.mp4${queryStr}`, {
      headers: buildWorkerHeaders(cfg),
      signal: AbortSignal.timeout(120_000),
    });
    if (!response.ok || !response.body) {
      await response.body?.cancel();
      throw new Error(`Không tải được video đã chuẩn hóa từ máy chủ xử lý (HTTP ${response.status})`);
    }
    await pipeline(response.body, fs.createWriteStream(convertedPath));
    if (!(await fs.promises.stat(convertedPath)).size) throw new Error("Video đã chuẩn hóa từ máy chủ bị rỗng");
    await fs.promises.rename(convertedPath, draftPath);
  }
  try {
    await fs.promises.copyFile(draftPath, latestLink);
  } catch {}
  latestDraftId = draftId;
  draftStore.set(draftId, {
    path: draftPath,
    version: videoFileKey(draftPath),
    remoteUrl: cfg.url,
    remoteVersion: meta.video_version,
    remoteDraftId: meta.draft_id || null,
  });
  return draftPath;
}

async function cleanUploadFiles(rawPath) {
  await Promise.allSettled([fs.promises.unlink(rawPath), fs.promises.unlink(`${rawPath}.browser.mp4`)]);
}

async function ensureVideoOnWorker(cfg, vidPath, draftId = null) {
  if (!cfg.url || !vidPath || !fs.existsSync(vidPath)) return {};
  const key = videoFileKey(vidPath);
  const cached = draftId ? draftStore.get(draftId) : null;
  if (cached && cached.remoteUrl === cfg.url && cached.version === key && cached.remoteVersion) {
    return { remoteVersion: cached.remoteVersion, remoteDraftId: cached.remoteDraftId };
  }
  const ext = path.extname(vidPath) || ".mp4";
  const stat = fs.statSync(vidPath);
  let remoteVersion;
  let remoteDraftId;

  try {
    if (stat.size <= CHUNK_SIZE_BYTES) {
      const upRes = await fetch(`${cfg.url}/api/upload-video?ext=${encodeURIComponent(ext)}`, {
        method: "POST",
        body: fs.createReadStream(vidPath),
        headers: buildWorkerHeaders(cfg, { "Content-Length": String(stat.size) }),
        duplex: "half",
        signal: AbortSignal.timeout(SETUP_TIMEOUT_MS),
      });
      if (!upRes.ok) {
        const errText = await upRes.text().catch(() => "");
        throw new Error(`Không đẩy được video lên máy chủ xử lý (${upRes.status}): ${errText.slice(0, 180)}`);
      }
      const meta = await upRes.json();
      if (!meta.ok) {
        throw new Error("Máy chủ xử lý không xác nhận được video.");
      }
      remoteVersion = meta.video_version;
      remoteDraftId = meta.draft_id || null;
    } else {
      const uploadId = `sync_${Date.now().toString(36)}_${randomUUID().slice(0, 6)}`;
      const total = Math.ceil(stat.size / CHUNK_SIZE_BYTES);
      for (let i = 0; i < total; i++) {
        const start = i * CHUNK_SIZE_BYTES;
        const end = Math.min(stat.size, start + CHUNK_SIZE_BYTES) - 1;
        const chRes = await fetch(
          `${cfg.url}/api/upload-chunk?id=${encodeURIComponent(uploadId)}&index=${i}&total=${total}&ext=${encodeURIComponent(ext)}`,
          {
            method: "POST",
            body: fs.createReadStream(vidPath, { start, end }),
            duplex: "half",
            headers: buildWorkerHeaders(cfg, { "Content-Length": String(end - start + 1) }),
            signal: AbortSignal.timeout(SETUP_TIMEOUT_MS),
          }
        );
        if (!chRes.ok) {
          const errText = await chRes.text().catch(() => "");
          throw new Error(`Lỗi chuyển mảnh ${i + 1}/${total} (${chRes.status}): ${errText.slice(0, 140)}`);
        }
      }
      const compRes = await fetch(`${cfg.url}/api/upload-complete`, {
        method: "POST",
        headers: buildWorkerHeaders(cfg, { "Content-Type": "application/json" }),
        body: JSON.stringify({ id: uploadId, total, ext, mode: "doubles", skip_probe: true }),
        signal: AbortSignal.timeout(SETUP_TIMEOUT_MS),
      });
      if (!compRes.ok) {
        const errText = await compRes.text().catch(() => "");
        throw new Error(`Lỗi ghép video trên máy chủ (${compRes.status}): ${errText.slice(0, 160)}`);
      }
      const compJson = await compRes.json().catch(() => ({}));
      if (!compJson.ok || !["COMPLETED", "RUNNING"].includes(compJson.status)) {
        throw new Error("Máy chủ xử lý không xác nhận đã nhận video");
      }
      remoteVersion = compJson.video_version;
      remoteDraftId = compJson.draft_id || null;
      if (compJson.status === "RUNNING") {
        const signal = AbortSignal.timeout(SETUP_TIMEOUT_MS);
        while (true) {
          await new Promise((r) => setTimeout(r, 700));
          const stRes = await fetch(`${cfg.url}/api/upload-status?id=${encodeURIComponent(uploadId)}`, {
            headers: buildWorkerHeaders(cfg),
            signal,
          });
          const stJson = await stRes.json().catch(() => ({}));
          if (!stRes.ok) throw new Error(`Lỗi đọc trạng thái tải lên (${stRes.status})`);
          if (stJson.status === "COMPLETED") {
            remoteVersion = stJson.result?.video_version || stJson.video_version;
            remoteDraftId = stJson.result?.draft_id || stJson.draft_id || null;
            break;
          }
          if (stJson.status === "FAILED") throw new Error(stJson.error || "Đồng bộ video lên máy chủ thất bại");
        }
      }
    }
    if (draftId) {
      draftStore.set(draftId, { path: vidPath, version: key, remoteUrl: cfg.url, remoteVersion, remoteDraftId });
    }
    return { remoteVersion, remoteDraftId };
  } catch (err) {
    if (err?.message?.startsWith("Không đẩy được") || err?.message?.startsWith("Lỗi ") || err?.message?.startsWith("Máy chủ ")) {
      throw err;
    }
    throw new Error(explainFetchError(err));
  }
}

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
    if (stat.size <= 0) {
      res.writeHead(416, { "Content-Range": "bytes */0" });
      res.end();
      return;
    }
    const rawRange = String(req.headers.range).replace(/^bytes=/i, "").trim();
    const parts = rawRange.split("-");
    let start = parts[0] === "" ? NaN : parseInt(parts[0], 10);
    let end = parts[1] === "" || parts[1] === undefined ? NaN : parseInt(parts[1], 10);
    if (Number.isNaN(start) && !Number.isNaN(end)) {
      start = Math.max(0, stat.size - end);
      end = stat.size - 1;
    } else {
      if (Number.isNaN(start)) start = 0;
      end = Number.isNaN(end) ? stat.size - 1 : Math.min(stat.size - 1, end);
    }
    if (start < 0 || start >= stat.size || start > end) {
      res.writeHead(416, {
        "Content-Range": `bytes */${stat.size}`,
        "Accept-Ranges": "bytes",
      });
      res.end();
      return;
    }
    res.writeHead(206, {
      "Content-Range": `bytes ${start}-${end}/${stat.size}`,
      "Accept-Ranges": "bytes",
      "Content-Length": end - start + 1,
      "Content-Type": contentType,
      "Cache-Control": "no-store, no-cache, must-revalidate",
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
    env: PYTHON_ENV,
    encoding: "utf-8",
    maxBuffer: 128 * 1024 * 1024,
  });
  if (proc.error) {
    throw proc.error;
  }
  if (proc.status !== 0) {
    const msg = (proc.stderr || proc.stdout || "Session store error").trim();
    throw new Error(msg);
  }
  return JSON.parse(proc.stdout.trim());
}

function serveSessionMatchJson(req, res, sid) {
  try {
    const meta = runSessionCli(["get", sid]);
    const hasEdits = meta?.edits && Object.keys(meta.edits).length > 0;
    const directMatchPath = path.join(STORAGE_DIR, sid, "match.json");
    if (!hasEdits && fs.existsSync(directMatchPath)) {
      return serveFile(req, res, directMatchPath);
    }
    const full = runSessionCli(["get", sid, "--with-match"]);
    return sendJson(res, 200, full.match);
  } catch (err) {
    return sendJson(res, 404, { error: String(err) });
  }
}

function buildAutoSetupScript(videoPath, mode = "auto", customFrame = null, rawInputPath = null, maxFrames = 0) {
  const customList = customFrame !== null ? `[${customFrame}]` : "None";
  const normBlock = rawInputPath
    ? `from ai_core.video_norm import ensure_browser_compatible_video
raw_p = pathlib.Path(r"${rawInputPath.replace(/\\/g, "\\\\")}")
norm_info = ensure_browser_compatible_video(raw_p, p, max_duration_sec=${MAX_VIDEO_DURATION_SEC})`
    : `norm_info = {"transcoded": False, "codec": "h264"}
`;
  return `
import json, pathlib, cv2, numpy as np
from ai_core.players import (
    auto_init_players_from_detections,
    detect_match_mode_from_frames,
    detect_players_yolo_batch,
    filter_image_player_detections,
    recover_missing_players_from_neighbors,
    require_yolo_pose_model,
    select_best_seed_frame_dets,
)
p = pathlib.Path(r"${videoPath.replace(/\\/g, "\\\\")}")
${normBlock}
req_mode = "${mode}"
cap = cv2.VideoCapture(str(p))
if not cap.isOpened():
    raise ValueError("Video tải lên không đọc được khung hình hợp lệ")
fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
if vw <= 0 or vh <= 0:
    cap.release()
    raise ValueError("Video tải lên không đọc được khung hình hợp lệ")
scope = min(n, ${maxFrames}) if n > 0 and ${maxFrames} > 0 else max(n, ${maxFrames})
custom_frames = ${customList}
cand_indices = []
if custom_frames:
    cand_indices.extend(i for i in custom_frames if i >= 0 and (scope <= 0 or i < scope))
if scope > 1:
    cand_indices.extend(round((scope - 1) * frac) for frac in (0.14, 0.28, 0.44, 0.60, 0.76, 0.88))
else:
    cand_indices.append(0)
cand_indices = list(dict.fromkeys(cand_indices))[:6]
sampled_frames = []
sampled_indices = []
for f_idx in cand_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ok_f, fr = cap.read()
    if not ok_f or fr is None:
        continue
    if float(np.mean(fr[::8, ::8])) < 14.0:
        continue
    sampled_frames.append(fr)
    sampled_indices.append(f_idx)
if not sampled_frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok_f, fr = cap.read()
    if ok_f and fr is not None:
        sampled_frames.append(fr)
        sampled_indices.append(0)
cap.release()
if not sampled_frames:
    raise ValueError("Video tải lên không đọc được khung hình hợp lệ")

from ai_core.multi_view import estimate_play_axis, suppress_static_spectators

raw_dets_list = []
ym = require_yolo_pose_model()
raw_dets_list = detect_players_yolo_batch(sampled_frames, ym)
raw_dets_list = suppress_static_spectators(raw_dets_list, vw, vh)
play_axis = estimate_play_axis(raw_dets_list, vw, vh) if raw_dets_list else None

mode_info = None
if req_mode == "auto" and raw_dets_list:
    mode_info = detect_match_mode_from_frames(raw_dets_list, None, None, vh, vw, play_axis=play_axis)
    resolved_mode = mode_info["mode"]
else:
    resolved_mode = "singles" if req_mode == "singles" else "doubles"

sample_frames = [
    filter_image_player_detections(dets, vh, vw, mode=resolved_mode, play_axis=play_axis)
    for dets in raw_dets_list
]
best_seed = select_best_seed_frame_dets(sample_frames, mode=resolved_mode, dims_m=None, play_axis=play_axis) if sample_frames else []
anchor_frame = next((i for i, ds in zip(sampled_indices, sample_frames) if ds is best_seed), sampled_indices[0]) if best_seed else sampled_indices[0]
nearby_samples = [ds for idx_s, ds in zip(sampled_indices, sample_frames) if ds is not best_seed]
merged_seed = recover_missing_players_from_neighbors(best_seed, nearby_samples, mode=resolved_mode, dims_m=None, play_axis=play_axis) if best_seed else []
players_init = auto_init_players_from_detections(merged_seed, mode=resolved_mode, dims_m=None, fill_missing=False, play_axis=play_axis) if merged_seed else []
best_f = anchor_frame
print(json.dumps({
    "ok": True,
    "mode": resolved_mode,
    "auto_detected_mode": bool(req_mode == "auto" and mode_info and mode_info.get("frames_evaluated", 0) > 0),
    "mode_votes": mode_info,
    "width": vw,
    "height": vh,
    "fps": fps,
    "frames": n,
    "durationSec": round(n / max(1.0, fps), 2),
    "transcoded": norm_info.get("transcoded", False),
    "codec": norm_info.get("codec", "h264"),
    "calib_points": [],
    "fallback_manual": False,
    "best_frame_idx": best_f,
    "anchor_frame_idx": anchor_frame if players_init else None,
    "detection_score": 1.0,
    "initial_players": players_init
}))
`;
}

function runAutoSetupProbeAsync(videoPath, mode = "doubles", customFrame = null, rawInputPath = null, maxFrames = 0) {
  const script = buildAutoSetupScript(videoPath, mode, customFrame, rawInputPath, maxFrames);
  return new Promise((resolve) => {
    const child = spawn(PYTHON_BIN, ["-c", script], { cwd: ROOT, env: PYTHON_ENV, timeout: SETUP_TIMEOUT_MS });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("close", (status) => resolve({ status: status ?? 1, stdout, stderr }));
    child.on("error", (err) => resolve({ status: 1, stdout, stderr: String(err) }));
  });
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
    thumbnail_url: "/api/sessions/mock_match_001/thumb.jpg",
    summary,
    edits: {},
    has_pdf: false,
    is_mock: true,
    match: mockDoc,
  };
}

function persistQueueSnapshot() {
  try {
    fs.mkdirSync(OUT_DIR, { recursive: true });
    const snapshot = [...jobsMap.values()].slice(-50).map((j) => ({
      job_id: j.job_id,
      status: j.status,
      progress: j.progress,
      message: j.message,
      error: j.error,
      session_id: j.session_id,
      draft_id: j.draft_id,
      createdAt: j.createdAt,
    }));
    fs.writeFileSync(path.join(OUT_DIR, "jobs_queue.json"), JSON.stringify(snapshot, null, 2), "utf-8");
  } catch {}
}

function getQueuePosition(jobId) {
  const idx = jobQueue.indexOf(jobId);
  return idx >= 0 ? idx + 1 : 0;
}

function formatJobResponse(job, includeMatch = false) {
  const payload = {
    ok: true,
    job_id: job.job_id,
    status: job.status,
    progress: job.progress,
    message: job.message,
    error: job.error || null,
    session_id: job.session_id || null,
    queue_position: job.status === "QUEUED" ? getQueuePosition(job.job_id) : 0,
    draft_id: job.draft_id || null,
    title: job.session_title || null,
    mode: job.calibData?.mode || null,
    initial_players: Array.isArray(job.calibData?.initial_players) ? job.calibData.initial_players : [],
    anchor_frame_idx: Number.isInteger(job.calibData?.anchor_frame_idx) ? job.calibData.anchor_frame_idx : null,
  };
  if (job.target_vid && fs.existsSync(job.target_vid)) {
    const vp = playbackLocation(job.target_vid, job.draft_id);
    payload.videoUrl = vp.videoUrl;
    payload.video_version = vp.video_version;
  }
  if (includeMatch && job.status === "COMPLETED" && job.matchOutPath && fs.existsSync(job.matchOutPath)) {
    payload.match = JSON.parse(fs.readFileSync(job.matchOutPath, "utf-8"));
  }
  return payload;
}

function saveCompletedSession(matchOutPath, targetVid, sessionTitle) {
  try {
    const sessDirId = `sess_${Date.now().toString(36)}_${randomUUID().slice(0, 4)}`;
    const sessVideoDest = path.join(STORAGE_DIR, sessDirId, "browser.mp4");
    fs.mkdirSync(path.dirname(sessVideoDest), { recursive: true });
    if (targetVid && fs.existsSync(targetVid)) {
      fs.copyFileSync(targetVid, sessVideoDest);
    }
    const saveArgs = ["save", "--match-json", matchOutPath, "--session-id", sessDirId];
    if (fs.existsSync(sessVideoDest)) saveArgs.push("--video-path", sessVideoDest);
    if (sessionTitle) saveArgs.push("--title", sessionTitle);
    const saved = runSessionCli(saveArgs);
    return saved.session_id;
  } catch (saveErr) {
    console.warn("Could not auto-save session:", saveErr.message);
    return null;
  }
}

async function runQueuedJob(job) {
  const cfg = loadWorkerConfig();
  if (job.status === "CANCELLED") return;
  job.status = "PROCESSING";
  job.progress = 8;
  job.message = "Đang chuẩn bị dữ liệu sân...";
  persistQueueSnapshot();

  const jobDir = path.join(JOBS_DIR, job.job_id);
  fs.mkdirSync(jobDir, { recursive: true });
  const calibPath = path.join(jobDir, "calib.json");
  const matchOutPath = path.join(jobDir, "match.json");
  job.matchOutPath = matchOutPath;

  if (cfg.resolvedTarget === "remote") {
    if (!cfg.url) {
      job.status = "FAILED";
      job.progress = 0;
      job.error = "Máy chủ xử lý chưa được cấu hình.";
      job.message = job.error;
      persistQueueSnapshot();
      return;
    }
    try {
      const synced = await ensureVideoOnWorker(cfg, job.target_vid, job.draft_id);
      const remoteRes = await fetch(`${cfg.url}/api/process`, {
        method: "POST",
        headers: buildWorkerHeaders(cfg, { "Content-Type": "application/json" }),
        body: JSON.stringify({
          ...job.calibData,
          draft_id: synced.remoteDraftId,
          video_version: synced.remoteVersion,
        }),
        signal: AbortSignal.timeout(SETUP_TIMEOUT_MS),
      });
      const rData = await remoteRes.json().catch(() => ({ error: "Phản hồi máy chủ không hợp lệ" }));
      if (!remoteRes.ok) {
        throw new Error(workflowErrorMessage(rData.error, "Không thể khởi chạy phân tích. Hãy thử lại."));
      }
      job.remote_url = cfg.url;
      job.remote_job_id = rData.job_id || null;
      job.message = "Đang xử lý video trên máy chủ...";
      persistQueueSnapshot();

      while (job.status === "PROCESSING") {
        await new Promise((r) => setTimeout(r, 1200));
        if (job.status === "CANCELLED") break;
        const stQs = job.remote_job_id ? `?job_id=${encodeURIComponent(job.remote_job_id)}` : "";
        const rRes = await fetch(`${cfg.url}/api/process-status${stQs}`, {
          headers: buildWorkerHeaders(cfg),
          signal: AbortSignal.timeout(15_000),
        });
        const rJob = await rRes.json().catch(() => null);
        if (!rRes.ok || !rJob) continue;
        if (typeof rJob.progress === "number") job.progress = Math.max(job.progress, Math.min(99, rJob.progress));
        if (rJob.message) job.message = rJob.message;
        if (rJob.status === "FAILED" || rJob.status === "CANCELLED") {
          job.status = rJob.status;
          job.progress = 0;
          job.error = rJob.status === "FAILED" ? workflowErrorMessage(rJob.error, "Không thể phân tích video. Hãy thử lại.") : null;
          persistQueueSnapshot();
          return;
        }
        if (rJob.status === "COMPLETED" && rJob.match) {
          fs.writeFileSync(matchOutPath, JSON.stringify(rJob.match), "utf-8");
          try {
            fs.writeFileSync(path.join(OUT_DIR, "uploaded_match.json"), JSON.stringify(rJob.match), "utf-8");
          } catch {}
          job.session_id = saveCompletedSession(matchOutPath, job.target_vid, job.session_title);
          job.status = "COMPLETED";
          job.progress = 100;
          job.message = "Hoàn tất phân tích!";
          persistQueueSnapshot();
          return;
        }
      }
    } catch (err) {
      if (job.status !== "CANCELLED") {
        job.status = "FAILED";
        job.progress = 0;
        job.message = "Lỗi phân tích video";
        job.error = err?.cause ? explainFetchError(err) : workflowErrorMessage(err, "Không thể phân tích video. Hãy thử lại.");
        persistQueueSnapshot();
      }
    }
    return;
  }

  fs.writeFileSync(calibPath, JSON.stringify(job.calibData, null, 2), "utf-8");
  const maxFrames = Number(job.calibData.max_frames ?? 0);
  const startFrame = Number(job.calibData.start_frame ?? 0);

  await new Promise((resolve) => {
    const child = spawn(
      PYTHON_BIN,
      [
        "-u",
        "-m",
        "ai_core.pipeline",
        "--video",
        job.target_vid,
        "--calib",
        calibPath,
        "--out",
        matchOutPath,
        "--player-stride",
        "0",
        "--max-frames",
        String(maxFrames),
        "--start-frame",
        String(startFrame),
      ],
      { cwd: ROOT, env: PYTHON_ENV }
    );
    job.childProcess = child;

    const workerLogPath = path.join(jobDir, "worker.log");
    let stderrBuf = "";
    const appendLog = (chunk) => {
      try {
        fs.appendFileSync(workerLogPath, chunk, "utf-8");
      } catch {}
    };
    createInterface({ input: child.stdout, crlfDelay: Infinity }).on("line", (line) => {
      console.log(line);
      if (!line.startsWith("PROGRESS:") && !line.startsWith("STATUS:")) {
        appendLog(line + "\n");
      }
      if (job.status !== "PROCESSING") return;
      const pct = Number(line.match(/^PROGRESS:(\d+)$/)?.[1]);
      if (Number.isFinite(pct) && pct >= job.progress) job.progress = Math.min(99, pct);
      if (line.startsWith("STATUS:")) job.message = line.slice("STATUS:".length).trim();
    });
    child.stderr.on("data", (d) => {
      const str = d.toString();
      process.stderr.write(str);
      appendLog(str);
      stderrBuf = (stderrBuf + str).slice(-8192);
    });
    child.on("error", (err) => {
      console.error("Analysis worker failed to start:", err);
      appendLog(`[error] ${err.message}\n`);
      stderrBuf = err.message;
    });
    child.on("close", (code, signal) => {
      job.childProcess = null;
      appendLog(`[exit] code=${code} signal=${signal || "none"}\n`);
      if (job.status === "CANCELLED") {
        persistQueueSnapshot();
        resolve();
        return;
      }
      if (code === 0 && fs.existsSync(matchOutPath)) {
        try {
          fs.copyFileSync(matchOutPath, path.join(OUT_DIR, "uploaded_match.json"));
        } catch {}
        job.session_id = saveCompletedSession(matchOutPath, job.target_vid, job.session_title);
        job.status = "COMPLETED";
        job.progress = 100;
        job.message = "Hoàn tất phân tích!";
        job.error = null;
      } else {
        console.error(`Analysis worker ${job.job_id} failed (code=${code}, signal=${signal || "none"})`);
        job.status = "FAILED";
        job.progress = 0;
        job.message = "Lỗi phân tích video";
        job.error = workflowErrorMessage(stderrBuf, "Không thể phân tích video. Hãy thử lại.");
      }
      persistQueueSnapshot();
      resolve();
    });
  });
}

function drainJobQueue() {
  while (runningJobCount < MAX_CONCURRENT_JOBS && jobQueue.length > 0) {
    const nextId = jobQueue.shift();
    const job = jobsMap.get(nextId);
    if (!job || job.status !== "QUEUED") continue;
    runningJobCount += 1;
    Promise.resolve(runQueuedJob(job))
      .catch((err) => {
        job.status = "FAILED";
        job.error = String(err?.message || err);
      })
      .finally(() => {
        runningJobCount = Math.max(0, runningJobCount - 1);
        drainJobQueue();
      });
  }
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://localhost:${PORT}`);
  const cfg = loadWorkerConfig();

  if (
    process.env.AI_WORKER_ROLE === "worker" &&
    url.pathname.startsWith("/api/") &&
    url.pathname !== "/api/system-status" &&
    url.pathname !== "/api/kaggle-status" &&
    !verifyWorkerRequestAuth(req)
  ) {
    return sendJson(res, 401, { ok: false, error: "Unauthorized worker request" });
  }

  // 0. Server-side System Readiness Status (no mutable public config)
  if (url.pathname === "/api/system-status" && req.method === "GET") {
    return sendJson(res, 200, {
      ok: true,
      ready: cfg.ready,
      mode: cfg.resolvedTarget,
      queue_depth: jobQueue.length + runningJobCount,
    });
  }

  if (url.pathname === "/api/kaggle-status" && req.method === "GET") {
    return sendJson(res, 200, {
      ok: true,
      ready: cfg.ready,
      is_kaggle_env: Boolean(process.env.KAGGLE_KERNEL_RUN_TYPE),
    });
  }

  if (url.pathname === "/api/kaggle-config" && req.method === "POST") {
    return sendJson(res, 410, {
      ok: false,
      error: "Cấu hình máy chủ xử lý được thiết lập sẵn trên hệ thống.",
    });
  }

  // 1. Stream video upload directly to isolated per-draft disk path
  if (
    (url.pathname === "/api/upload-video" || url.pathname === "/api/upload" || url.pathname === "/upload") &&
    req.method === "POST"
  ) {
    fs.mkdirSync(OUT_DIR, { recursive: true });
    const draftId = `draft_${randomUUID().slice(0, 12)}`;
    const ext = (url.searchParams.get("ext") || ".mp4").replace(/[^a-zA-Z0-9.]/g, "");
    const rawVidPath = path.join(OUT_DIR, `uploaded_raw_${randomUUID()}${ext.startsWith(".") ? ext : "." + ext}`);
    const stagedBrowser = `${rawVidPath}.browser.mp4`;
    const ws = fs.createWriteStream(rawVidPath);
    let totalBytes = 0;
    let aborted = false;
    let receiving = true;

    req.on("data", (chunk) => {
      totalBytes += chunk.length;
      if (totalBytes > MAX_UPLOAD_BYTES && !aborted) {
        aborted = true;
        ws.destroy();
        sendJson(res, 413, { error: "Video vượt quá giới hạn 300 MB" });
      }
    });
    req.once("aborted", () => {
      aborted = true;
      ws.destroy();
    });
    ws.once("close", async () => {
      if (receiving) {
        await cleanUploadFiles(rawVidPath);
      }
    });
    req.pipe(ws);
    ws.on("finish", async () => {
      if (aborted) return;
      receiving = false;
      try {
        if (cfg.resolvedTarget === "remote") {
          if (!cfg.url) {
            return sendJson(res, 503, { ok: false, error: "Máy chủ xử lý chưa sẵn sàng." });
          }
          const upRes = await fetch(`${cfg.url}/api/upload-video?ext=${encodeURIComponent(ext)}`, {
            method: "POST",
            body: fs.createReadStream(rawVidPath),
            duplex: "half",
            headers: buildWorkerHeaders(cfg, { "Content-Length": String(totalBytes) }),
            signal: AbortSignal.timeout(SETUP_TIMEOUT_MS),
          });
          const meta = await upRes.json().catch(() => ({ ok: false, error: "Phản hồi máy chủ không hợp lệ" }));
          if (!upRes.ok || !meta.ok) {
            return sendJson(res, upRes.status >= 400 ? upRes.status : 422, {
              ok: false,
              error: meta.error || `Máy chủ xử lý trả lỗi (${upRes.status})`,
            });
          }
          const draftPath = await publishRemoteVideo(cfg, meta, rawVidPath, draftId);
          return sendJson(res, 200, {
            ...meta,
            ok: true,
            ...playbackLocation(draftPath, draftId),
            sizeBytes: totalBytes,
            executed_on: "remote",
          });
        }

        const probe = await runAutoSetupProbeAsync(stagedBrowser, "auto", null, rawVidPath);
        if (probe.status !== 0 || !probe.stdout) {
          console.warn("Upload setup failed:", probe.stderr);
          return sendJson(res, 422, { ok: false, error: workflowErrorMessage(probe.stderr, "Không thể chuẩn bị video. Hãy thử lại.") });
        }
        const meta = JSON.parse(probe.stdout.trim().split(/\r?\n/).at(-1));
        const draftPath = await publishLocalDraftFile(stagedBrowser, draftId);
        sendJson(res, 200, { ok: true, ...meta, ...playbackLocation(draftPath, draftId), sizeBytes: totalBytes });
      } catch (err) {
        sendJson(res, 502, { ok: false, error: err?.cause ? explainFetchError(err) : err.message });
      } finally {
        await cleanUploadFiles(rawVidPath);
      }
    });
    ws.on("error", (err) => {
      if (!aborted) sendJson(res, 500, { error: String(err) });
    });
    return;
  }

  // 1a. Chunked Upload (>= 8MB) + Async Auto-Setup
  if (url.pathname === "/api/upload-chunk" && req.method === "POST") {
    try {
      const safeId = String(url.searchParams.get("id") || "").replace(/[^a-zA-Z0-9_-]/g, "");
      const idx = Number(url.searchParams.get("index") ?? NaN);
      const total = Number(url.searchParams.get("total") ?? NaN);
      const ext = (url.searchParams.get("ext") || ".mp4").replace(/[^a-zA-Z0-9.]/g, "");
      if (!safeId) return sendJson(res, 400, { ok: false, error: "Thiếu mã phiên tải lên (id)" });
      if (!Number.isInteger(idx) || !Number.isInteger(total) || idx < 0 || idx >= total || total > MAX_CHUNKS) {
        return sendJson(res, 400, { ok: false, error: "Chỉ số hoặc số mảnh tải lên không hợp lệ" });
      }

      const chunkDir = path.join(OUT_DIR, "chunks", safeId);
      fs.mkdirSync(chunkDir, { recursive: true });
      const partPath = path.join(chunkDir, `part_${idx}`);
      const chunks = [];
      let byteCount = 0;
      for await (const ch of req) {
        byteCount += ch.length;
        if (byteCount > 32 * 1024 * 1024) {
          return sendJson(res, 413, { ok: false, error: "Kích thước một mảnh vượt quá 32 MB" });
        }
        chunks.push(ch);
      }
      const buf = Buffer.concat(chunks);
      fs.writeFileSync(partPath, buf);

      if (cfg.resolvedTarget === "remote") {
        if (!cfg.url) {
          return sendJson(res, 503, { ok: false, error: "Máy chủ xử lý chưa sẵn sàng." });
        }
        try {
          const chRes = await fetch(
            `${cfg.url}/api/upload-chunk?id=${encodeURIComponent(safeId)}&index=${idx}&total=${total}&ext=${encodeURIComponent(ext)}`,
            {
              method: "POST",
              body: buf,
              headers: buildWorkerHeaders(cfg),
              signal: AbortSignal.timeout(SETUP_TIMEOUT_MS),
            }
          );
          if (!chRes.ok) {
            const errTxt = await chRes.text().catch(() => "");
            return sendJson(res, chRes.status >= 400 ? chRes.status : 502, {
              ok: false,
              error: `Lỗi chuyển mảnh ${idx + 1}/${total} (${chRes.status}): ${errTxt.slice(0, 140)}`,
            });
          }
        } catch (err) {
          return sendJson(res, 502, { ok: false, error: explainFetchError(err) });
        }
      }
      return sendJson(res, 200, { ok: true, id: safeId, index: idx, sizeBytes: buf.length });
    } catch (err) {
      return sendJson(res, 500, { ok: false, error: String(err) });
    }
  }

  if (url.pathname === "/api/upload-complete" && req.method === "POST") {
    let rawVidPath = null;
    try {
      pruneUploadJobs();
      const payload = await readJsonBody(req);
      const safeId = String(payload.id || "").replace(/[^a-zA-Z0-9_-]/g, "");
      const total = Number(payload.total);
      const ext = String(payload.ext || ".mp4").replace(/[^a-zA-Z0-9.]/g, "");
      const mode = payload.mode === "singles" ? "singles" : payload.mode === "doubles" ? "doubles" : "auto";
      const skipProbe = Boolean(payload.skip_probe);
      if (!safeId) return sendJson(res, 400, { ok: false, error: "Thiếu mã phiên tải lên (id)" });
      if (!Number.isInteger(total) || total < 1 || total > MAX_CHUNKS) {
        return sendJson(res, 400, { ok: false, error: "Số mảnh tải lên không hợp lệ" });
      }
      if (cfg.resolvedTarget === "remote" && !cfg.url) {
        return sendJson(res, 503, { ok: false, error: "Máy chủ xử lý chưa sẵn sàng." });
      }

      const chunkDir = path.join(OUT_DIR, "chunks", safeId);
      let sizeBytes = 0;
      for (let i = 0; i < total; i++) {
        const size = fs.statSync(path.join(chunkDir, `part_${i}`), { throwIfNoEntry: false })?.size;
        if (!size) return sendJson(res, 422, { ok: false, error: `Thiếu mảnh video #${i + 1}/${total}` });
        sizeBytes += size;
      }
      if (sizeBytes > MAX_UPLOAD_BYTES) {
        return sendJson(res, 413, { ok: false, error: "Video vượt quá giới hạn 300 MB" });
      }
      const draftId = `draft_${randomUUID().slice(0, 12)}`;
      rawVidPath = path.join(OUT_DIR, `uploaded_raw_${randomUUID()}${ext.startsWith(".") ? ext : "." + ext}`);
      const stagedBrowser = `${rawVidPath}.browser.mp4`;
      await mergeChunksToFile(chunkDir, total, rawVidPath);
      if (fs.statSync(rawVidPath).size !== sizeBytes) throw new Error("Các mảnh video đã thay đổi trong khi ghép");
      for (let i = 0; i < total; i++) fs.unlinkSync(path.join(chunkDir, `part_${i}`));
      if (fs.readdirSync(chunkDir).length === 0) fs.rmdirSync(chunkDir);

      if (skipProbe) {
        const draftPath = await publishLocalDraftFile(rawVidPath, draftId);
        return sendJson(res, 200, { ok: true, id: safeId, status: "COMPLETED", sizeBytes, ...playbackLocation(draftPath, draftId) });
      }

      const job = {
        ok: true,
        id: safeId,
        status: "RUNNING",
        progress: 86,
        message: "Đang chuẩn bị video & nhận diện VĐV...",
        result: null,
        error: null,
        updatedAt: Date.now(),
      };
      uploadJobs.set(safeId, job);
      sendJson(res, 202, { ok: true, id: safeId, status: "RUNNING" });

      (async () => {
        try {
          if (cfg.resolvedTarget === "remote") {
            const signal = AbortSignal.timeout(SETUP_TIMEOUT_MS);
            const rComp = await fetch(`${cfg.url}/api/upload-complete`, {
              method: "POST",
              headers: buildWorkerHeaders(cfg, { "Content-Type": "application/json" }),
              body: JSON.stringify({ id: safeId, total, ext, mode }),
              signal,
            });
            if (!rComp.ok) {
              const txt = await rComp.text().catch(() => "");
              throw new Error(`Máy chủ trả lỗi (${rComp.status}): ${txt.slice(0, 160)}`);
            }
            while (true) {
              await new Promise((r) => setTimeout(r, 800));
              const stRes = await fetch(`${cfg.url}/api/upload-status?id=${encodeURIComponent(safeId)}`, {
                headers: buildWorkerHeaders(cfg),
                signal,
              });
              const stJson = await stRes.json().catch(() => null);
              if (!stRes.ok || !stJson) throw new Error(`Lỗi đọc trạng thái tải lên (${stRes.status})`);
              if (typeof stJson.progress === "number") job.progress = stJson.progress;
              if (stJson.message) job.message = stJson.message;
              job.updatedAt = Date.now();
              if (stJson.status === "FAILED") throw new Error(stJson.error || "Tự động canh sân thất bại");
              if (stJson.status === "COMPLETED" && stJson.result) {
                const draftPath = await publishRemoteVideo(cfg, stJson.result, rawVidPath, draftId);
                job.status = "COMPLETED";
                job.progress = 100;
                job.updatedAt = Date.now();
                job.result = {
                  ...stJson.result,
                  ok: true,
                  ...playbackLocation(draftPath, draftId),
                  sizeBytes,
                  executed_on: "remote",
                };
                break;
              }
            }
          } else {
            const probe = await runAutoSetupProbeAsync(stagedBrowser, mode, null, rawVidPath);
            if (probe.status !== 0 || !probe.stdout) {
              console.warn("Upload setup failed:", probe.stderr);
              throw new Error(workflowErrorMessage(probe.stderr, "Không thể chuẩn bị video. Hãy thử lại."));
            }
            const lines = probe.stdout.trim().split(/\r?\n/);
            const meta = JSON.parse(lines[lines.length - 1]);
            const draftPath = await publishLocalDraftFile(stagedBrowser, draftId);
            job.status = "COMPLETED";
            job.progress = 100;
            job.updatedAt = Date.now();
            job.result = {
              ok: true,
              ...playbackLocation(draftPath, draftId),
              sizeBytes,
              ...meta,
            };
          }
        } catch (bgErr) {
          job.status = "FAILED";
          job.updatedAt = Date.now();
          job.error = bgErr?.cause ? explainFetchError(bgErr) : (bgErr?.message || String(bgErr));
        } finally {
          await cleanUploadFiles(rawVidPath);
        }
      })();
      return;
    } catch (err) {
      if (rawVidPath) await cleanUploadFiles(rawVidPath);
      return sendJson(res, 500, { ok: false, error: explainFetchError(err) });
    }
  }

  if (url.pathname === "/api/upload-status" && req.method === "GET") {
    const safeId = String(url.searchParams.get("id") || "").replace(/[^a-zA-Z0-9_-]/g, "");
    const job = uploadJobs.get(safeId);
    if (!job) return sendJson(res, 404, { ok: false, error: "Không tìm thấy phiên tải video" });
    return sendJson(res, 200, job);
  }

  // 1b. On-demand Auto-Calibrate Court & Auto-Detect Players on active video
  if (url.pathname === "/api/auto-setup" && req.method === "POST") {
    try {
      const payload = await readJsonBody(req);
      const { draftId, videoPath: uploadedVid } = resolveActiveDraft(payload.draft_id);
      if (payload.useUploadedVideo) {
        if (!fs.existsSync(uploadedVid)) {
          return sendJson(res, 422, { ok: false, error: "Chưa có video để canh sân. Hãy tải video lên." });
        }
        if (!isCurrentVideo(uploadedVid, payload.video_version)) {
          return sendJson(res, 409, { ok: false, error: "Video đã thay đổi. Hãy tải lại video." });
        }
      }
      if (cfg.resolvedTarget === "remote") {
        if (!cfg.url) {
          return sendJson(res, 503, { ok: false, error: "Máy chủ xử lý chưa sẵn sàng." });
        }
        const synced = payload.useUploadedVideo ? await ensureVideoOnWorker(cfg, uploadedVid, draftId) : {};
        const remoteRes = await fetch(`${cfg.url}/api/auto-setup`, {
          method: "POST",
          headers: buildWorkerHeaders(cfg, { "Content-Type": "application/json" }),
          body: JSON.stringify({
            ...payload,
            draft_id: synced.remoteDraftId,
            video_version: synced.remoteVersion,
          }),
          signal: AbortSignal.timeout(SETUP_TIMEOUT_MS),
        });
        const remoteData = await remoteRes.json().catch(() => ({ ok: false, error: "Phản hồi máy chủ không hợp lệ" }));
        return sendJson(res, remoteRes.status, { ...remoteData, executed_on: "remote" });
      }

      const mode = payload.mode === "singles" ? "singles" : payload.mode === "doubles" ? "doubles" : "auto";
      const videoToUse = payload.useUploadedVideo
        ? uploadedVid
        : path.join(ROOT, "fixtures", "reference", "reference_match.mp4");
      const currentFrame = Number.isSafeInteger(payload.currentFrame) && payload.currentFrame >= 0 ? payload.currentFrame : null;
      const maxFrames = Number.isSafeInteger(payload.max_frames) && payload.max_frames > 0 ? payload.max_frames : 0;
      const probe = await runAutoSetupProbeAsync(videoToUse, mode, currentFrame, null, maxFrames);
      if (probe.status !== 0 || !probe.stdout) {
        console.warn("Auto-setup failed:", probe.stderr);
        return sendJson(res, 422, { ok: false, error: workflowErrorMessage(probe.stderr, "Không thể tự động dò sân và VĐV. Hãy thử lại.") });
      }
      const lines = probe.stdout.trim().split(/\r?\n/);
      return sendJson(res, 200, JSON.parse(lines[lines.length - 1]));
    } catch (err) {
      return sendJson(res, 500, { ok: false, error: err?.cause ? explainFetchError(err) : String(err?.message || err) });
    }
  }

  // 2. Start / cancel / poll queued analysis pipeline
  if (url.pathname === "/api/cancel-process" && req.method === "POST") {
    const reqJobId = url.searchParams.get("job_id") || latestJobId;
    const job = reqJobId ? jobsMap.get(reqJobId) : null;
    if (job) {
      const wasQueued = job.status === "QUEUED";
      job.status = "CANCELLED";
      job.message = "Đã hủy phân tích.";
      if (wasQueued) {
        const qIdx = jobQueue.indexOf(job.job_id);
        if (qIdx >= 0) jobQueue.splice(qIdx, 1);
      }
      if (job.remote_url) {
        const qs = job.remote_job_id ? `?job_id=${encodeURIComponent(job.remote_job_id)}` : "";
        await fetch(`${job.remote_url}/api/cancel-process${qs}`, {
          method: "POST",
          headers: buildWorkerHeaders(cfg),
        }).catch(() => {});
      }
      if (job.childProcess && !job.childProcess.killed) {
        try {
          if (process.platform === "win32") {
            spawnSync("taskkill", ["/PID", String(job.childProcess.pid), "/T", "/F"]);
          } else {
            job.childProcess.kill("SIGTERM");
          }
        } catch {}
        job.childProcess = null;
      }
      persistQueueSnapshot();
    }
    return sendJson(res, 200, { ok: true, job_id: job?.job_id || null, status: "CANCELLED" });
  }

  if (url.pathname === "/api/process" && req.method === "POST") {
    try {
      const calibData = await readJsonBody(req);
      const maxFrames = Number(calibData.max_frames ?? 0);
      const startFrame = Number(calibData.start_frame ?? 0);
      if (![startFrame, maxFrames].every((value) => Number.isSafeInteger(value) && value >= 0)) {
        return sendJson(res, 422, { error: "Đoạn phân tích không hợp lệ. Hãy chọn lại thời lượng." });
      }
      if (calibData.initial_players?.length && isAnchorOutsideRange(calibData.anchor_frame_idx, startFrame, maxFrames)) {
        return sendJson(res, 422, { error: ANCHOR_OUTSIDE_MESSAGE });
      }
      const { draftId, videoPath: targetVid } = resolveActiveDraft(calibData.draft_id);
      if (!fs.existsSync(targetVid)) {
        return sendJson(res, 422, { error: "Chưa có video để phân tích. Hãy tải video lên." });
      }
      if (!isCurrentVideo(targetVid, calibData.video_version)) {
        return sendJson(res, 409, { error: "Video đã thay đổi. Hãy tải lại video." });
      }
      if (cfg.resolvedTarget === "remote" && !cfg.url) {
        return sendJson(res, 503, { error: "Máy chủ xử lý chưa sẵn sàng." });
      }

      const sessionTitle = typeof calibData.title === "string" && calibData.title.trim() ? calibData.title.trim() : "";
      const jobId = `job_${randomUUID().slice(0, 12)}`;
      const job = {
        job_id: jobId,
        status: "QUEUED",
        progress: 0,
        message: "Đang xếp hàng chờ phân tích...",
        error: null,
        session_id: null,
        draft_id: draftId,
        target_vid: targetVid,
        calibData,
        session_title: sessionTitle,
        remote_url: null,
        remote_job_id: null,
        childProcess: null,
        matchOutPath: null,
        createdAt: Date.now(),
      };
      jobsMap.set(jobId, job);
      jobQueue.push(jobId);
      latestJobId = jobId;
      persistQueueSnapshot();
      drainJobQueue();

      return sendJson(res, 200, {
        ok: true,
        job_id: jobId,
        status: job.status,
        queue_position: getQueuePosition(jobId),
        executed_on: cfg.resolvedTarget,
      });
    } catch (err) {
      return sendJson(res, 500, { error: err?.cause ? explainFetchError(err) : String(err?.message || err) });
    }
  }

  if (url.pathname === "/api/process-status" && req.method === "GET") {
    const explicitJobId = url.searchParams.get("job_id");
    const reqJobId = explicitJobId || latestJobId;
    const job = reqJobId ? jobsMap.get(reqJobId) : null;
    if (!job) {
      if (explicitJobId) {
        return sendJson(res, 200, {
          status: "FAILED",
          progress: 0,
          message: "Phiên phân tích đã bị gián đoạn",
          error: "Hệ thống vừa khởi động lại. Hãy bấm phân tích lại.",
          session_id: null,
        });
      }
      const matchOutPath = path.join(OUT_DIR, "uploaded_match.json");
      if (fs.existsSync(matchOutPath)) {
        return sendJson(res, 200, {
          status: "COMPLETED",
          progress: 100,
          message: "Hoàn tất phân tích!",
          error: null,
          session_id: null,
          match: JSON.parse(fs.readFileSync(matchOutPath, "utf-8")),
        });
      }
      return sendJson(res, 200, { status: "IDLE", progress: 0, message: "", error: null, session_id: null });
    }
    return sendJson(res, 200, formatJobResponse(job, true));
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
      fs.writeFileSync(tmpJson, JSON.stringify(payload.match), "utf-8");
      try {
        const sidToUse = payload.session_id ? String(payload.session_id) : `sess_${Date.now().toString(36)}`;
        const args = ["save", "--match-json", tmpJson, "--session-id", sidToUse];
        const uploadedVid = path.join(OUT_DIR, "uploaded_input.mp4");
        const isMock = String(payload.match?.match_id || "").startsWith("mock_");
        if (!isMock && fs.existsSync(uploadedVid)) {
          const sessVid = path.join(STORAGE_DIR, sidToUse, "browser.mp4");
          fs.mkdirSync(path.dirname(sessVid), { recursive: true });
          fs.copyFileSync(uploadedVid, sessVid);
          args.push("--video-path", sessVid);
        }
        if (payload.title) args.push("--title", String(payload.title));
        if (payload.notes) args.push("--notes", String(payload.notes));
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

  const sessMatch = url.pathname.match(
    /^\/api\/sessions\/([^/]+)(\/match|\/video|\/thumb\.jpg|\/report\/pdf|\/report\.pdf|\/export\/video|\/export\/video\/status|\/export\/video\.mp4)?$/
  );
  if (sessMatch) {
    const sid = decodeURIComponent(sessMatch[1]);
    const sub = sessMatch[2] || "";

    if (
      (sub === "/export/video" && req.method === "POST") ||
      (sub === "/export/video/status" && req.method === "GET") ||
      (sub === "/export/video.mp4" && req.method === "GET")
    ) {
      const isMock = sid === "mock_match_001" && process.env.MOCK === "1";
      const outMp4 = isMock ? path.join(OUT_DIR, "mock_hud_export.mp4") : path.join(STORAGE_DIR, sid, "hud_export.mp4");
      const statusUrl = `/api/sessions/${encodeURIComponent(sid)}/export/video.mp4`;

      if (sub === "/export/video/status") {
        const job = exportJobs.get(sid);
        if (job) {
          return sendJson(res, 200, {
            ok: true,
            status: job.status,
            progress: job.progress,
            video_url: job.status === "READY" ? statusUrl : undefined,
            size_bytes: job.status === "READY" && fs.existsSync(outMp4) ? fs.statSync(outMp4).size : undefined,
            error: job.error || null,
          });
        }
        if (fs.existsSync(outMp4)) {
          return sendJson(res, 200, {
            ok: true,
            status: "READY",
            progress: 100,
            video_url: statusUrl,
            size_bytes: fs.statSync(outMp4).size,
            error: null,
          });
        }
        return sendJson(res, 200, { ok: true, status: "IDLE", progress: 0, error: null });
      }

      if (sub === "/export/video.mp4") {
        if (!fs.existsSync(outMp4)) {
          return sendJson(res, 404, { error: "Video đã xuất chưa sẵn sàng" });
        }
        return serveFile(req, res, outMp4, {
          "Content-Disposition": `attachment; filename="${sid}_smashlog.mp4"`,
        });
      }

      try {
        const body = await readJsonBody(req);
        const layers = body?.layers && typeof body.layers === "object" ? body.layers : {};
        let videoPath;
        let matchPath;
        let cleanupMatch = false;

        if (isMock) {
          videoPath = path.join(ROOT, "fixtures", "mock_video.webm");
          matchPath = path.join(ROOT, "fixtures", "mock_match.json");
        } else {
          const browserVid = path.join(STORAGE_DIR, sid, "browser.mp4");
          const inputVid = path.join(STORAGE_DIR, sid, "input.mp4");
          videoPath = fs.existsSync(browserVid) ? browserVid : inputVid;
          if (!fs.existsSync(videoPath)) {
            return sendJson(res, 404, { error: "Không tìm thấy video gốc của buổi này" });
          }
          const meta = runSessionCli(["get", sid]);
          const hasEdits = meta?.edits && Object.keys(meta.edits).length > 0;
          const directMatch = path.join(STORAGE_DIR, sid, "match.json");
          if (!hasEdits && fs.existsSync(directMatch)) {
            matchPath = directMatch;
          } else {
            const full = runSessionCli(["get", sid, "--with-match"]);
            matchPath = path.join(STORAGE_DIR, sid, "match_export_tmp.json");
            fs.writeFileSync(matchPath, JSON.stringify(full.match), "utf-8");
            cleanupMatch = true;
          }
        }

        const cacheKey = `${fs.statSync(matchPath).mtimeMs}:${JSON.stringify(layers)}`;
        const existing = exportJobs.get(sid);
        if (existing?.status === "EXPORTING") {
          return sendJson(res, 202, { ok: true, status: "EXPORTING", progress: existing.progress });
        }
        if (existing?.status === "READY" && existing.cacheKey === cacheKey && fs.existsSync(outMp4)) {
          if (cleanupMatch && fs.existsSync(matchPath)) fs.unlinkSync(matchPath);
          return sendJson(res, 200, {
            ok: true,
            status: "READY",
            progress: 100,
            video_url: statusUrl,
            size_bytes: fs.statSync(outMp4).size,
          });
        }

        const expJob = { status: "EXPORTING", progress: 1, cacheKey, error: null };
        exportJobs.set(sid, expJob);
        const exportScript = path.join(__dirname, "scripts", "export_hud_video.mjs");
        const child = spawn(
          process.execPath,
          [exportScript, "--video", videoPath, "--match", matchPath, "--out", outMp4, "--layers", JSON.stringify(layers)],
          { cwd: __dirname }
        );
        let stderrBuf = "";
        createInterface({ input: child.stdout, crlfDelay: Infinity }).on("line", (line) => {
          const pct = Number(line.match(/^PROGRESS:(\d+)$/)?.[1]);
          if (Number.isFinite(pct) && pct >= expJob.progress) expJob.progress = Math.min(99, pct);
        });
        child.stderr.on("data", (d) => {
          stderrBuf = (stderrBuf + d.toString()).slice(-2048);
        });
        child.on("close", (code) => {
          if (cleanupMatch && fs.existsSync(matchPath)) {
            try {
              fs.unlinkSync(matchPath);
            } catch {}
          }
          if (code === 0 && fs.existsSync(outMp4)) {
            expJob.status = "READY";
            expJob.progress = 100;
          } else {
            expJob.status = "FAILED";
            expJob.error = `Không xuất được video (${code}): ${stderrBuf.slice(-200)}`;
          }
        });
        return sendJson(res, 202, { ok: true, status: "EXPORTING", progress: 1 });
      } catch (err) {
        return sendJson(res, 500, { error: String(err?.message || err) });
      }
    }

    if (sid === "mock_match_001" && process.env.MOCK === "1") {
      const mockRec = getMockSessionRecord();
      if (!mockRec) return sendJson(res, 404, { error: "Mock fixture missing" });
      if (sub === "" && req.method === "GET") return sendJson(res, 200, mockRec);
      if (sub === "/match" && req.method === "GET") return sendJson(res, 200, mockRec.match);
      if (sub === "/video" && req.method === "GET") {
        return serveFile(req, res, path.join(ROOT, "fixtures", "mock_video.webm"));
      }
      if (sub === "/thumb.jpg" && req.method === "GET") {
        const mockThumb = path.join(OUT_DIR, "mock_thumb.jpg");
        if (!fs.existsSync(mockThumb)) {
          fs.mkdirSync(OUT_DIR, { recursive: true });
          const mockVid = path.join(ROOT, "fixtures", "mock_video.webm");
          spawnSync(
            PYTHON_BIN,
            [
              "-c",
              `import pathlib; from backend.sessions import extract_video_thumbnail; extract_video_thumbnail(pathlib.Path(r"${mockVid.replace(/\\/g, "\\\\")}"), pathlib.Path(r"${mockThumb.replace(/\\/g, "\\\\")}"), target_frame=90)`,
            ],
            { cwd: ROOT, encoding: "utf-8" }
          );
        }
        return serveFile(req, res, mockThumb);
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
      return serveSessionMatchJson(req, res, sid);
    }

    if (sub === "/video" && req.method === "GET") {
      const browserVid = path.join(STORAGE_DIR, sid, "browser.mp4");
      const inputVid = path.join(STORAGE_DIR, sid, "input.mp4");
      if (fs.existsSync(browserVid)) return serveFile(req, res, browserVid);
      if (fs.existsSync(inputVid)) return serveFile(req, res, inputVid);
      return sendJson(res, 404, { error: "Video không tồn tại cho buổi này" });
    }

    if (sub === "/thumb.jpg" && req.method === "GET") {
      const directThumb = path.join(STORAGE_DIR, sid, "thumb.jpg");
      if (fs.existsSync(directThumb)) {
        return serveFile(req, res, directThumb);
      }
      try {
        const resThumb = runSessionCli(["thumb", sid]);
        if (resThumb.path && fs.existsSync(resThumb.path)) {
          return serveFile(req, res, resThumb.path);
        }
      } catch {}
      return sendJson(res, 404, { error: "Không tìm thấy ảnh thu nhỏ cho buổi này" });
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
    const draftParam = url.searchParams.get("draft");
    const videoPath = draftParam
      ? getDraftVideoPath(draftParam)
      : path.join(OUT_DIR, "uploaded_input.mp4");
    const version = url.searchParams.get("version");
    if (version !== null && !isCurrentVideo(videoPath, version)) {
      return sendJson(res, 409, { error: "Video đã thay đổi. Hãy mở lại phiên hoặc tải lại video." });
    }
    return serveFile(req, res, videoPath);
  }

  if (url.pathname === "/api/match") {
    if (req.method === "DELETE") {
      try {
        for (const fname of ["uploaded_match.json", "uploaded_input.mp4", "uploaded_calib.json"]) {
          const p = path.join(OUT_DIR, fname);
          if (fs.existsSync(p)) fs.unlinkSync(p);
        }
      } catch {}
      latestDraftId = null;
      return sendJson(res, 200, { deleted: true });
    }
    const sidParam = url.searchParams.get("session");
    if (sidParam) {
      if (sidParam === "mock_match_001" && process.env.MOCK === "1") {
        return serveFile(req, res, path.join(ROOT, "fixtures", "mock_match.json"));
      }
      return serveSessionMatchJson(req, res, sidParam);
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
