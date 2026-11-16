import { courtToPx, projectFootRingPx, solveCourtCalibration } from "/src/lib/projection.mjs";
import { createScoreManager } from "/js/score.mjs";
import { renderHudFrame } from "/js/hud.mjs";
import { computeGameAwards } from "/js/summary.mjs";
import { initReactIconsUI, renderReactButton } from "/js/react_icons_ui.mjs";

initReactIconsUI();

const stageWrap = document.getElementById("stage-wrap");
const stageEl = document.getElementById("stage");
const video = document.getElementById("match-video");
const canvas = document.getElementById("hud-canvas");
const ctx = canvas.getContext("2d");
const calibCanvas = document.getElementById("calib-canvas");
const calibCtx = calibCanvas.getContext("2d");
const calibBanner = document.getElementById("calib-banner");
const emptyStageOverlay = document.getElementById("empty-stage-overlay");

const studioDock = document.getElementById("studio-dock");
const setupPanel = document.getElementById("setup-panel");
const summaryPanel = document.getElementById("summary-panel");
const tabBtnSetup = document.getElementById("tab-btn-setup");
const tabBtnSummary = document.getElementById("tab-btn-summary");
const modePill = document.getElementById("mode-pill");

const calibStatusEl = document.getElementById("calib-status");
const assignStatusEl = document.getElementById("assign-status");
const playerEditListEl = document.getElementById("player-edit-list");
const btnProcess = document.getElementById("btn-process");
const btnCancelProcess = document.getElementById("btn-cancel-process");
const btnToggleCalib = document.getElementById("btn-toggle-calib");
const btnAutoAiSetup = document.getElementById("btn-auto-ai-setup");
const btnAutoCalib = document.getElementById("btn-auto-calib");
const btnClearCalib = document.getElementById("btn-clear-calib");
const modeSelect = document.getElementById("court-mode");
const maxFramesSelect = document.getElementById("max-frames-select");

const videoFileInput = document.getElementById("video-file-input");
const uploadStatusEl = document.getElementById("upload-status");
const uploadProgTrack = document.getElementById("upload-progress-track");
const uploadProgFill = document.getElementById("upload-progress-fill");

const timelineSlider = document.getElementById("timeline-slider");
const btnPlayPause = document.getElementById("btn-play-pause");
const btnSeekBack = document.getElementById("btn-seek-back");
const btnSeekFwd = document.getElementById("btn-seek-fwd");
const btnMute = document.getElementById("btn-mute");
const volumeSlider = document.getElementById("volume-slider");
const audioStateLabel = document.getElementById("audio-state-label");
const btnSpeed = document.getElementById("btn-speed");
const debugEl = document.getElementById("debug-frame");

const btnScoreA = document.getElementById("btn-score-a");
const btnScoreB = document.getElementById("btn-score-b");
const btnScoreUndo = document.getElementById("btn-score-undo");
const btnScoreReset = document.getElementById("btn-score-reset");
const scoreDisplay = document.getElementById("score-display");
const setDisplay = document.getElementById("set-display");
const dockScoreA = document.getElementById("dock-score-a");
const dockScoreB = document.getElementById("dock-score-b");
const btnDockScoreA = document.getElementById("btn-dock-score-a");
const btnDockScoreB = document.getElementById("btn-dock-score-b");
const scoreHistoryList = document.getElementById("score-history-list");

const heatmapCanvas = document.getElementById("heatmap-canvas");
const bestShotCardEl = document.getElementById("best-shot-card");
const rallySummaryBadgeEl = document.getElementById("rally-summary-badge");
const shotsCountBadgeEl = document.getElementById("shots-count-badge");
const summaryPlayersEl = document.getElementById("summary-players");
const shotsListEl = document.getElementById("shots-list");
const btnDeleteData = document.getElementById("btn-delete-data");

const navHud = document.getElementById("nav-hud");
const navSetup = document.getElementById("nav-setup");
const navSummary = document.getElementById("nav-summary");

const PLAYER_COLORS = ["#38bdf8", "#34d399", "#f59e0b", "#a78bfa"];

const layerState = {
  topBar: true,
  footRings: true,
  playerTags: true,
  lockOn: true,
  moveTable: true,
  courtMap: true,
};

let matchData = null;
let videoMetaDim = { width: 1280, height: 720 };
let isCalibMode = false;
let isScrubbing = false;
let lastAutoRallyId = 0;
let manualScoreOverride = false;
let hasUploadedVideo = false;
let draggingHandle = null;

const scoreManager = createScoreManager();
window.__scoreState = scoreManager.state;
window.__currentFrameIdx = 0;
window.__lastHudRenderStats = null;
window.__calibState = { mode: "doubles", points: [], reprojErrorM: 999.0, gridDrawn: false };
window.__assignedPlayers = [];
window.__heatmapDrawn = false;
window.__dataDeleted = false;

function fitStageToVideo() {
  if (window.innerWidth < 900) {
    stageEl.style.width = "390px";
    stageEl.style.height = "844px";
    canvas.width = 390;
    canvas.height = 844;
    calibCanvas.width = 390;
    calibCanvas.height = 844;
    return;
  }
  const rect = stageWrap.getBoundingClientRect();
  const maxW = Math.max(320, rect.width - 12);
  const maxH = Math.max(320, rect.height - 12);
  const vw = video.videoWidth || matchData?.video?.width || videoMetaDim.width || 1280;
  const vh = video.videoHeight || matchData?.video?.height || videoMetaDim.height || 720;
  const scale = Math.min(maxW / vw, maxH / vh);
  const dispW = Math.round(vw * scale);
  const dispH = Math.round(vh * scale);
  stageEl.style.width = `${dispW}px`;
  stageEl.style.height = `${dispH}px`;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(dispW * dpr);
  canvas.height = Math.round(dispH * dpr);
  calibCanvas.width = Math.round(dispW * dpr);
  calibCanvas.height = Math.round(dispH * dpr);
}

window.addEventListener("resize", () => {
  fitStageToVideo();
  if (isCalibMode) renderCalibOverlay();
  else renderFrame(window.__currentFrameIdx || 0);
});

video.addEventListener("loadedmetadata", () => {
  if (video.videoWidth && video.videoHeight) {
    videoMetaDim = { width: video.videoWidth, height: video.videoHeight };
  }
  fitStageToVideo();
  if (isCalibMode) renderCalibOverlay();
  else renderFrame(window.__currentFrameIdx || 0);
});

document.querySelectorAll("#layer-toggles input[type=checkbox]").forEach((cb) => {
  cb.addEventListener("change", (e) => {
    layerState[e.target.dataset.layer] = e.target.checked;
    renderFrame(window.__currentFrameIdx || 0);
  });
});

function drawRoundedPanel(c, x, y, w, h, r, fill, stroke, lineW = 1) {
  c.beginPath();
  c.roundRect(x, y, w, h, r);
  if (fill) {
    c.fillStyle = fill;
    c.fill();
  }
  if (stroke) {
    c.strokeStyle = stroke;
    c.lineWidth = lineW;
    c.stroke();
  }
}

// ============================================================================
// SWISS MINIMALIST HUD RENDERER
// ============================================================================
function renderFrame(frameIdx) {
  if (!matchData || !matchData.frames?.length) return;
  const total = matchData.frames.length;
  const fps = matchData.video?.fps || 30;
  const vidFrames = video.duration && Number.isFinite(video.duration) ? Math.round(video.duration * fps) : total;
  const maxSliderIdx = Math.max(total - 1, vidFrames - 1);
  if (timelineSlider && !isScrubbing) {
    timelineSlider.max = String(maxSliderIdx);
    timelineSlider.value = String(Math.min(maxSliderIdx, Math.max(0, frameIdx)));
  }

  const cw = canvas.width;
  const ch = canvas.height;
  if (frameIdx >= total) {
    debugEl.textContent = `frame_idx: ${frameIdx} (${(frameIdx / fps).toFixed(2)}s)`;
    ctx.clearRect(0, 0, cw, ch);
    return;
  }
  const idx = Math.max(0, frameIdx);
  window.__currentFrameIdx = idx;

  const frame = matchData.frames[idx];
  debugEl.textContent = `frame_idx: ${idx} (${frame.t.toFixed(2)}s)`;

  const pastShots = (matchData.shots || []).filter((s) => s.frame <= idx);
  const lastShot = pastShots.length ? pastShots[pastShots.length - 1] : (matchData.shots && matchData.shots[0]);

  if (!scoreManager.state.manualOverride && Array.isArray(matchData.rallies)) {
    scoreManager.syncFromRallies(matchData.rallies, idx);
    if (scoreDisplay) scoreDisplay.textContent = `${scoreManager.state.teamA} - ${scoreManager.state.teamB}`;
    if (setDisplay) setDisplay.textContent = `Set: ${scoreManager.state.setA} - ${scoreManager.state.setB} · Giao: Đội ${scoreManager.state.serving}`;
    if (dockScoreA) dockScoreA.textContent = String(scoreManager.state.teamA);
    if (dockScoreB) dockScoreB.textContent = String(scoreManager.state.teamB);
  }

  const stats = renderHudFrame(ctx, matchData, idx, layerState, scoreManager.state, cw, ch);
  window.__lastHudRenderStats = stats;
}

// ============================================================================
// FRAME-ACCURATE VIDEO SYNC LOOP
// ============================================================================
function syncFromMediaTime(mediaTime) {
  if (!matchData || !matchData.video) return;
  const frameIdx = Math.round(mediaTime * matchData.video.fps);
  if (!isCalibMode) {
    renderFrame(frameIdx);
  }
}

function startSyncLoop() {
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    const onFrame = (_now, metadata) => {
      syncFromMediaTime(metadata.mediaTime);
      video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
  } else {
    const onRaf = () => {
      syncFromMediaTime(video.currentTime);
      requestAnimationFrame(onRaf);
    };
    requestAnimationFrame(onRaf);
  }
  video.addEventListener("seeked", () => {
    syncFromMediaTime(video.currentTime);
  });
}

window.__seekToTime = async (targetSec) => {
  if (!matchData) throw new Error("Match data not loaded");
  if (video.readyState < 1) {
    await new Promise((res) => {
      const done = () => {
        video.removeEventListener("loadedmetadata", done);
        video.removeEventListener("error", done);
        res();
      };
      video.addEventListener("loadedmetadata", done);
      video.addEventListener("error", done);
      setTimeout(done, 1200);
    });
  }
  await new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      video.removeEventListener("seeked", finish);
      syncFromMediaTime(targetSec);
      resolve();
    };
    video.addEventListener("seeked", finish);
    video.currentTime = targetSec;
    setTimeout(finish, 800);
  });
};

// ============================================================================
// ON-VIDEO COURT CALIBRATION & DRAGGABLE HANDLES + PLAYER TAGGING
// ============================================================================
function getVideoCoordSpace() {
  return {
    vw: videoMetaDim.width || matchData?.video?.width || 1280,
    vh: videoMetaDim.height || matchData?.video?.height || 720,
  };
}

function getTargetCourtCoords(mode) {
  const w = mode === "doubles" ? 6.1 : 5.18;
  return [
    [0.0, 0.0],
    [w, 0.0],
    [0.0, 6.7],
    [w, 6.7],
    [0.0, 13.4],
    [w, 13.4],
  ];
}

function renderPlayerEditRows() {
  if (!playerEditListEl) return;
  playerEditListEl.innerHTML = "";
  window.__assignedPlayers.forEach((ap, idx) => {
    const row = document.createElement("div");
    row.className = "player-edit-row";
    const col = PLAYER_COLORS[idx % PLAYER_COLORS.length];
    row.innerHTML = `
      <span class="color-dot" style="background:${col};"></span>
      <input type="text" value="${ap.name}" data-pidx="${idx}" style="flex:1; min-width:0;" />
      <select data-pteam="${idx}">
        <option value="A" ${ap.team === "A" ? "selected" : ""}>Đội A (Gần)</option>
        <option value="B" ${ap.team === "B" ? "selected" : ""}>Đội B (Xa)</option>
      </select>
    `;
    row.querySelector("input").addEventListener("input", (e) => {
      window.__assignedPlayers[idx].name = e.target.value;
      renderCalibOverlay();
    });
    row.querySelector("select").addEventListener("change", (e) => {
      window.__assignedPlayers[idx].team = e.target.value;
      renderCalibOverlay();
    });
    playerEditListEl.appendChild(row);
  });
}

function renderCalibOverlay() {
  const { vw, vh } = getVideoCoordSpace();
  const sx = calibCanvas.width / vw;
  const sy = calibCanvas.height / vh;
  const u = Math.max(0.85, Math.min(calibCanvas.width / 410, calibCanvas.height / 820));
  calibCtx.clearRect(0, 0, calibCanvas.width, calibCanvas.height);

  const pts = window.__calibState.points;
  const mode = modeSelect.value;
  window.__calibState.mode = mode;
  const wM = mode === "doubles" ? 6.1 : 5.18;

  if (pts.length >= 6) {
    const { H, reprojErrorM } = solveCourtCalibration(pts);
    window.__calibState.reprojErrorM = reprojErrorM;
    window.__calibState.gridDrawn = true;

    const lines = [
      [[0, 0], [wM, 0]],
      [[wM, 0], [wM, 13.4]],
      [[wM, 13.4], [0, 13.4]],
      [[0, 13.4], [0, 0]],
      [[0, 6.7], [wM, 6.7]],
      [[0, 4.72], [wM, 4.72]],
      [[0, 8.68], [wM, 8.68]],
      [[wM / 2, 0], [wM / 2, 4.72]],
      [[wM / 2, 8.68], [wM / 2, 13.4]],
    ];

    calibCtx.save();
    const cCorners = [[0, 0], [wM, 0], [wM, 13.4], [0, 13.4]].map(([xm, ym]) => courtToPx(H, xm, ym));
    calibCtx.beginPath();
    cCorners.forEach(([px, py], i) => {
      if (i === 0) calibCtx.moveTo(px * sx, py * sy);
      else calibCtx.lineTo(px * sx, py * sy);
    });
    calibCtx.closePath();
    calibCtx.fillStyle = reprojErrorM <= 0.25 ? "rgba(250, 250, 250, 0.07)" : "rgba(239, 68, 68, 0.14)";
    calibCtx.fill();

    for (const [[x1, y1], [x2, y2]] of lines) {
      const [px1, py1] = courtToPx(H, x1, y1);
      const [px2, py2] = courtToPx(H, x2, y2);
      calibCtx.beginPath();
      calibCtx.moveTo(px1 * sx, py1 * sy);
      calibCtx.lineTo(px2 * sx, py2 * sy);
      const isNet = y1 === 6.7 && y2 === 6.7;
      calibCtx.strokeStyle = reprojErrorM > 0.25 ? "#ef4444" : isNet ? "#fafafa" : "rgba(250, 250, 250, 0.65)";
      calibCtx.lineWidth = (isNet ? 2.2 : 1.5) * u;
      calibCtx.stroke();
    }
    calibCtx.restore();

    const locked = reprojErrorM > 0.25;
    btnProcess.disabled = locked;
    calibStatusEl.textContent = `Điểm: ${pts.length}/6 · Sai số chiếu: ${reprojErrorM.toFixed(2)}m ${
      locked ? "(Chỉnh lại P3/P4 khớp vạch lưới)" : "(Hợp lệ — Sẵn sàng phân tích)"
    }`;
    calibStatusEl.style.color = locked ? "#ef4444" : "#fafafa";
  } else {
    window.__calibState.reprojErrorM = 999.0;
    window.__calibState.gridDrawn = false;
    btnProcess.disabled = true;
    const labels = ["Góc Xa-Trái", "Góc Xa-Phải", "Cọc Lưới Trái", "Cọc Lưới Phải", "Góc Gần-Trái", "Góc Gần-Phải"];
    calibStatusEl.textContent = `Điểm: ${pts.length}/6 — Chấm lên video: ${labels[pts.length]}`;
    calibStatusEl.style.color = "#a1a1aa";
  }

  // Draw draggable court corner handles P1..P6
  const ptNames = ["P1 Xa-Trái", "P2 Xa-Phải", "P3 Lưới-Trái", "P4 Lưới-Phải", "P5 Gần-Trái", "P6 Gần-Phải"];
  pts.forEach((p, idx) => {
    const cx = p.px[0] * sx;
    const cy = p.px[1] * sy;
    calibCtx.beginPath();
    calibCtx.arc(cx, cy, 6.5 * u, 0, Math.PI * 2);
    calibCtx.fillStyle = "#fafafa";
    calibCtx.fill();
    calibCtx.strokeStyle = "#09090b";
    calibCtx.lineWidth = 2 * u;
    calibCtx.stroke();

    drawRoundedPanel(calibCtx, cx + 10 * u, cy - 10 * u, 68 * u, 17 * u, 3 * u, "rgba(9, 9, 11, 0.88)", "rgba(255,255,255,0.22)", 1);
    calibCtx.fillStyle = "#fafafa";
    calibCtx.font = `600 ${Math.round(9.5 * u)}px "Inter", sans-serif`;
    calibCtx.fillText(ptNames[idx] || `P${idx + 1}`, cx + 14 * u, cy + 2 * u);
  });

  // Draw assigned player markers on video
  window.__assignedPlayers.forEach((ap, idx) => {
    const cx = ap.px[0] * sx;
    const cy = ap.px[1] * sy;
    const col = PLAYER_COLORS[idx % PLAYER_COLORS.length];

    calibCtx.beginPath();
    calibCtx.arc(cx, cy, 7.5 * u, 0, Math.PI * 2);
    calibCtx.fillStyle = col;
    calibCtx.fill();
    calibCtx.strokeStyle = "#09090b";
    calibCtx.lineWidth = 2 * u;
    calibCtx.stroke();

    drawRoundedPanel(calibCtx, cx - 36 * u, cy - 28 * u, 72 * u, 18 * u, 4 * u, "rgba(9, 9, 11, 0.9)", "rgba(255,255,255,0.2)", 1);
    calibCtx.fillStyle = "#fafafa";
    calibCtx.font = `600 ${Math.round(9.5 * u)}px "Inter", sans-serif`;
    calibCtx.fillText(`${ap.name} (${ap.team})`, cx - 31 * u, cy - 16 * u);
  });

  assignStatusEl.textContent = `Đã gán: ${window.__assignedPlayers.length}`;
}

function setCalibOverlayActive(active) {
  isCalibMode = active;
  calibCanvas.style.display = active ? "block" : "none";
  calibBanner.style.display = active ? "block" : "none";
  canvas.style.display = active ? "none" : "block";
  if (btnToggleCalib) {
    renderReactButton(btnToggleCalib, active ? "eyeOff" : "eye", active ? "Xem HUD" : "Lưới sân", 12);
  }
  if (modePill) {
    modePill.textContent = active ? "CALIBRATE" : "HUD LIVE";
  }
  if (active) {
    video.pause();
    if (btnPlayPause) renderReactButton(btnPlayPause, "play", "", 15);
    renderCalibOverlay();
  } else {
    renderFrame(window.__currentFrameIdx || 0);
  }
}

window.__addCalibPointPx = (px, py) => {
  const targets = getTargetCourtCoords(modeSelect.value);
  const idx = window.__calibState.points.length;
  if (idx < 6) {
    window.__calibState.points.push({ px: [px, py], court_m: targets[idx] });
    setCalibOverlayActive(true);
  }
};

window.__moveCalibPointPx = (idx, px, py) => {
  if (window.__calibState.points[idx]) {
    window.__calibState.points[idx].px = [px, py];
    renderCalibOverlay();
  }
};

window.__resetCalibValid = () => {
  const { vw, vh } = getVideoCoordSpace();
  window.__calibState.points = [];
  if (vw === 886 && vh === 1920) {
    for (const [px, py] of [
      [230, 760],
      [656, 760],
      [171.84, 1014.44],
      [714.16, 1014.44],
      [70, 1460],
      [816, 1460],
    ]) {
      window.__addCalibPointPx(px, py);
    }
  } else {
    const p1 = [vw * 0.26, vh * 0.44];
    const p2 = [vw * 0.74, vh * 0.44];
    const p5 = [vw * 0.08, vh * 0.88];
    const p6 = [vw * 0.92, vh * 0.88];
    const tmp = [
      { px: p1, court_m: [0, 0] },
      { px: p2, court_m: [6.1, 0] },
      { px: [0, 0], court_m: [0, 6.7] },
      { px: [0, 0], court_m: [6.1, 6.7] },
      { px: p5, court_m: [0, 13.4] },
      { px: p6, court_m: [6.1, 13.4] },
    ];
    const { H } = solveCourtCalibration(tmp);
    const w = modeSelect.value === "doubles" ? 6.1 : 5.18;
    const p3 = courtToPx(H, 0.0, 6.7);
    const p4 = courtToPx(H, w, 6.7);
    for (const pt of [p1, p2, p3, p4, p5, p6]) {
      window.__addCalibPointPx(pt[0], pt[1]);
    }
  }
};

window.__assignPlayerTap = (px, py, name, team) => {
  const id = `p${window.__assignedPlayers.length + 1}`;
  window.__assignedPlayers.push({ id, name, team, px: [px, py] });
  renderPlayerEditRows();
  renderCalibOverlay();
};

function eventToVideoPx(e) {
  const rect = calibCanvas.getBoundingClientRect();
  const { vw, vh } = getVideoCoordSpace();
  return [
    ((e.clientX - rect.left) / rect.width) * vw,
    ((e.clientY - rect.top) / rect.height) * vh,
  ];
}

calibCanvas.addEventListener("pointerdown", (e) => {
  const [px, py] = eventToVideoPx(e);
  const { vw, vh } = getVideoCoordSpace();
  const hitRadius = Math.max(vw, vh) * 0.032;

  for (let i = 0; i < window.__calibState.points.length; i++) {
    const [hx, hy] = window.__calibState.points[i].px;
    if (Math.hypot(px - hx, py - hy) <= hitRadius) {
      draggingHandle = { type: "calib", idx: i };
      calibCanvas.setPointerCapture(e.pointerId);
      return;
    }
  }
  for (let i = 0; i < window.__assignedPlayers.length; i++) {
    const [hx, hy] = window.__assignedPlayers[i].px;
    if (Math.hypot(px - hx, py - hy) <= hitRadius) {
      draggingHandle = { type: "player", idx: i };
      calibCanvas.setPointerCapture(e.pointerId);
      return;
    }
  }

  if (window.__calibState.points.length < 6) {
    window.__addCalibPointPx(px, py);
  } else if (window.__assignedPlayers.length < 4) {
    const idx = window.__assignedPlayers.length + 1;
    const team = py > vh * 0.54 ? "A" : "B";
    const defaultNames = ["P1 (Gần)", "P2 (Gần)", "P3 (Xa)", "P4 (Xa)"];
    window.__assignPlayerTap(px, py, defaultNames[idx - 1] || `Player ${idx}`, team);
  }
});

calibCanvas.addEventListener("pointermove", (e) => {
  if (!draggingHandle) return;
  const [px, py] = eventToVideoPx(e);
  if (draggingHandle.type === "calib") {
    const idx = draggingHandle.idx;
    window.__calibState.points[idx].px = [px, py];
    if (window.__calibState.points.length === 6 && (idx === 0 || idx === 1 || idx === 4 || idx === 5)) {
      const { H } = solveCourtCalibration(window.__calibState.points);
      const w = modeSelect.value === "doubles" ? 6.1 : 5.18;
      window.__calibState.points[2].px = courtToPx(H, 0.0, 6.7);
      window.__calibState.points[3].px = courtToPx(H, w, 6.7);
    }
    renderCalibOverlay();
  } else if (draggingHandle.type === "player") {
    window.__assignedPlayers[draggingHandle.idx].px = [px, py];
    renderCalibOverlay();
  }
});

calibCanvas.addEventListener("pointerup", () => {
  draggingHandle = null;
});

// ============================================================================
// SUMMARY & HEATMAP PANEL (SWISS MONOCHROME)
// ============================================================================
const SHOT_TYPE_VN = {
  Smash: { label: "Đập cầu" },
  Drive: { label: "Phản tạt" },
  Clear: { label: "Phông cầu" },
  Drop: { label: "Bỏ nhỏ" },
  Serve: { label: "Giao cầu" },
  Lift: { label: "Phòng thủ" },
};

function inferShotTypeClient(shot, idx) {
  if (shot.shot_type && SHOT_TYPE_VN[shot.shot_type]) return shot.shot_type;
  if (idx === 0 && (!shot.speed_kmh || shot.speed_kmh < 105)) return "Serve";
  const spd = shot.speed_kmh || 0;
  if (spd >= 115) return "Smash";
  const distNet = shot.to_court_m ? Math.abs(shot.to_court_m[1] - 6.7) : 3.0;
  if (distNet <= 2.2 && spd < 90) return "Drop";
  if (distNet >= 4.0) return "Clear";
  return "Drive";
}

function evaluatePlayerStyle(summaryItem, playerShots) {
  let maxShotKmh = 0;
  let smashCount = 0;
  for (let i = 0; i < playerShots.length; i++) {
    const s = playerShots[i];
    if (s.speed_kmh && s.speed_kmh > maxShotKmh) maxShotKmh = s.speed_kmh;
    if (inferShotTypeClient(s, i) === "Smash") smashCount++;
  }
  const front = summaryItem?.zones_pct?.front || 0;
  const back = summaryItem?.zones_pct?.back || 0;
  const dist = summaryItem?.total_distance_m || 0;

  if (maxShotKmh >= 120 || smashCount >= 2) {
    return { badge: "Tấn công cuối sân", desc: "Tốc độ cầu cao, chủ động dứt điểm từ cuối sân." };
  }
  if (front >= 38) {
    return { badge: "Kiểm soát lưới", desc: "Chủ động bắt lưới, bỏ nhỏ và phản tạt nhanh." };
  }
  if (back >= 45) {
    return { badge: "Điều cầu cuối sân", desc: "Bao quát phần sân sau, phông cầu sâu." };
  }
  if (dist >= 22) {
    return { badge: "Di chuyển rộng", desc: "Phạm vi hoạt động lớn trên mặt sân." };
  }
  return { badge: "Cân bằng", desc: "Phân bổ vị trí ổn định giữa công và thủ." };
}

function renderSummaryPanel() {
  if (!matchData || !matchData.players?.length) return;
  const playerMap = Object.fromEntries(matchData.players.map((p) => [p.id, p]));
  const fps = matchData.video.fps || 30;

  let bestShot = null;
  for (const s of matchData.shots) {
    if (s.speed_kmh != null && (!bestShot || s.speed_kmh > bestShot.speed_kmh)) {
      bestShot = s;
    }
  }
  if (!bestShot && matchData.shots.length > 0) {
    bestShot = matchData.shots[0];
  }

  if (shotsCountBadgeEl) {
    shotsCountBadgeEl.textContent = `${matchData.shots.length} chạm · ${matchData.rallies.length} pha cầu`;
  }
  if (rallySummaryBadgeEl) {
    const lastR = matchData.rallies[matchData.rallies.length - 1];
    if (lastR && Array.isArray(lastR.score_after)) {
      rallySummaryBadgeEl.textContent = `Đội A ${lastR.score_after[0]} - ${lastR.score_after[1]} Đội B`;
    } else {
      rallySummaryBadgeEl.textContent = `${matchData.rallies.length} pha cầu`;
    }
  }

  if (bestShotCardEl) {
    if (bestShot) {
      const pInfo = playerMap[bestShot.player_id] || { name: bestShot.player_id, team: "A" };
      const stKey = inferShotTypeClient(bestShot, bestShot.idx - 1);
      const stMeta = SHOT_TYPE_VN[stKey] || SHOT_TYPE_VN.Drive;
      const tSec = (bestShot.frame / fps).toFixed(2);
      bestShotCardEl.innerHTML = `
        <div class="best-shot-banner">
          <div>
            <div style="font-size:11.5px; color:var(--text-main); font-weight:600;">
              ${pInfo.name} <span style="color:var(--text-muted); font-weight:400;">(Đội ${pInfo.team})</span>
              <span class="shot-badge">${stMeta.label}</span>
            </div>
            <div style="font-size:10.5px; color:var(--text-muted); margin-top:3px;">
              Cú chạm #${bestShot.idx} · ${tSec}s
            </div>
            <button class="btn" id="btn-jump-best-shot" type="button" style="margin-top:6px; padding:3px 8px; font-size:10.5px;">
              Xem pha cầu
            </button>
          </div>
          <div style="text-align:right;">
            <div class="best-shot-speed">${bestShot.speed_kmh ? Math.round(bestShot.speed_kmh) : "--"}</div>
            <div style="font-size:9.5px; color:var(--text-muted); font-weight:500;">KM/H MAX</div>
          </div>
        </div>
      `;
      const jumpBtn = document.getElementById("btn-jump-best-shot");
      if (jumpBtn) {
        renderReactButton(jumpBtn, "play", "Xem pha cầu", { size: 11 });
        jumpBtn.addEventListener("click", () => {
          window.__jumpToShot(bestShot.idx);
        });
      }
    } else {
      bestShotCardEl.innerHTML = `<div style="font-size:11px; color:var(--text-muted);">Chưa ghi nhận cú chạm cầu.</div>`;
    }
  }

  const awards = computeGameAwards(matchData);
  let awardsHtml = "";
  if (awards && awards.mvp) {
    const mvpP = awards.mvp.player;
    const mvpS = awards.mvp.summary;
    const rmP = awards.runningMachine?.player || mvpP;
    const bhP = awards.bigHitter?.player || mvpP;
    const nkP = awards.netKing?.player || mvpP;

    awardsHtml = `
      <div class="scouting-card">
        <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--border); padding-bottom:6px;">
          <div style="font-size:11px; font-weight:600; color:var(--text-main); letter-spacing:0.3px;">TỔNG HỢP TRẬN ĐẤU</div>
          <div style="font-size:10.5px; color:var(--text-muted);">${awards.totalShots} chạm · ${awards.totalRallies} rally · ${awards.durationSec}s</div>
        </div>
        <div style="display:grid; grid-template-columns:1fr 1.3fr; gap:8px;">
          <div style="background:var(--bg-base); border:1px solid var(--border); border-radius:4px; padding:8px; text-align:center;">
            <div style="font-size:9.5px; font-weight:600; color:var(--text-muted); letter-spacing:0.4px; margin-bottom:2px;">MVP TRẬN ĐẤU</div>
            <div style="font-weight:600; font-size:13px; color:var(--text-main);">${mvpP.name}</div>
            <div style="font-size:10px; color:var(--text-muted);">Đội ${mvpP.team}</div>
            <div style="margin-top:6px; font-size:10.5px; color:var(--text-muted);">
              <div>Di chuyển: <b style="color:var(--text-main);">${mvpS.total_distance_m.toFixed(1)}m</b></div>
              <div>Chạm cầu: <b style="color:var(--text-main);">${awards.mvp.shotsCount}</b></div>
            </div>
          </div>
          <div style="display:flex; flex-direction:column; gap:4px; justify-content:center;">
            <div style="background:var(--bg-base); border:1px solid var(--border); border-radius:4px; padding:4px 8px; display:flex; justify-content:space-between; align-items:center;">
              <div>
                <div style="font-size:9px; color:var(--text-muted);">QUÃNG ĐƯỜNG DÀI NHẤT</div>
                <div style="font-size:11px; font-weight:500; color:var(--text-main);">${rmP.name}</div>
              </div>
              <div style="font-family:var(--font-num); font-size:13px; font-weight:700; color:var(--text-main);">${(awards.runningMachine?.dist || 0).toFixed(1)}m</div>
            </div>
            <div style="background:var(--bg-base); border:1px solid var(--border); border-radius:4px; padding:4px 8px; display:flex; justify-content:space-between; align-items:center;">
              <div>
                <div style="font-size:9px; color:var(--text-muted);">CHẠM CẦU NHIỀU NHẤT</div>
                <div style="font-size:11px; font-weight:500; color:var(--text-main);">${bhP.name}</div>
              </div>
              <div style="font-family:var(--font-num); font-size:13px; font-weight:700; color:var(--text-main);">${awards.bigHitter?.shotsCount || 0} cú</div>
            </div>
            <div style="background:var(--bg-base); border:1px solid var(--border); border-radius:4px; padding:4px 8px; display:flex; justify-content:space-between; align-items:center;">
              <div>
                <div style="font-size:9px; color:var(--text-muted);">KIỂM SOÁT TRÊN LƯỚI</div>
                <div style="font-size:11px; font-weight:500; color:var(--text-main);">${nkP.name}</div>
              </div>
              <div style="font-family:var(--font-num); font-size:13px; font-weight:700; color:var(--text-main);">${Math.round(awards.netKing?.netPct || 0)}%</div>
            </div>
          </div>
        </div>
      </div>
    `;
  }

  let cardsHtml = "";
  for (const p of matchData.players) {
    const s = matchData.summary[p.id];
    if (!s) continue;
    const pShots = matchData.shots.filter((sh) => sh.player_id === p.id);
    let maxShotKmh = 0;
    for (const sh of pShots) {
      if (sh.speed_kmh && sh.speed_kmh > maxShotKmh) maxShotKmh = sh.speed_kmh;
    }
    const maxRunMps = s.max_speed_mps.toFixed(2);
    const styleInfo = evaluatePlayerStyle(s, pShots);
    const fPct = Math.round(s.zones_pct.front || 0);
    const mPct = Math.round(s.zones_pct.mid || 0);
    const bPct = Math.max(0, 100 - fPct - mPct);

    cardsHtml += `
      <div class="scouting-card">
        <div class="scouting-header">
          <div style="display:flex; align-items:center; gap:6px;">
            <span class="color-dot" style="background:${p.color};"></span>
            <span style="color:var(--text-main); font-weight:600; font-size:12px;">${p.name}</span>
            <span style="font-size:10.5px; color:var(--text-muted);">Đội ${p.team}</span>
          </div>
          <span class="style-badge">${styleInfo.badge}</span>
        </div>
        <div style="font-size:10.5px; color:var(--text-muted);">${styleInfo.desc}</div>
        <div class="scouting-grid">
          <div>
            <div class="stat-cell-val">${pShots.length}</div>
            <div class="stat-cell-lbl">Chạm cầu</div>
          </div>
          <div>
            <div class="stat-cell-val">${maxShotKmh ? Math.round(maxShotKmh) : "--"}</div>
            <div class="stat-cell-lbl">Cầu max (km/h)</div>
          </div>
          <div>
            <div class="stat-cell-val">${s.total_distance_m.toFixed(1)}m</div>
            <div class="stat-cell-lbl">Quãng đường</div>
          </div>
          <div>
            <div class="stat-cell-val">${maxRunMps}</div>
            <div class="stat-cell-lbl">Tốc độ (m/s)</div>
          </div>
        </div>
        <div>
          <div style="display:flex; justify-content:space-between; font-size:9.5px; color:var(--text-muted); margin-bottom:4px;">
            <span>Lưới: <b style="color:var(--text-main)">${fPct}%</b></span>
            <span>Giữa: <b style="color:var(--text-main)">${mPct}%</b></span>
            <span>Cuối: <b style="color:var(--text-main)">${bPct}%</b></span>
          </div>
          <div class="zone-bar">
            <div style="width:${fPct}%; background:#fafafa;"></div>
            <div style="width:${mPct}%; background:#71717a;"></div>
            <div style="width:${bPct}%; background:#3f3f46;"></div>
          </div>
        </div>
      </div>
    `;
  }
  summaryPlayersEl.innerHTML = awardsHtml + cardsHtml;

  // Draw Architectural 2D Court Heatmap
  const hctx = heatmapCanvas.getContext("2d");
  const hw = heatmapCanvas.width;
  const hh = heatmapCanvas.height;
  hctx.fillStyle = "#09090b";
  hctx.fillRect(0, 0, hw, hh);
  hctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
  hctx.strokeRect(2, 2, hw - 4, hh - 4);
  hctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
  hctx.beginPath();
  hctx.moveTo(0, hh / 2);
  hctx.lineTo(hw, hh / 2);
  hctx.stroke();

  const cw_m = matchData.court.dims_m.width || 6.1;
  for (const f of matchData.frames) {
    for (const p of matchData.players) {
      const pf = f.players[p.id];
      if (!pf || !pf.foot_court_m) continue;
      const hx = (pf.foot_court_m[0] / cw_m) * hw;
      const hy = (pf.foot_court_m[1] / 13.4) * hh;
      hctx.fillStyle = (p.color || "#ffffff") + "14";
      hctx.beginPath();
      hctx.arc(hx, hy, 8, 0, Math.PI * 2);
      hctx.fill();
    }
  }
  window.__heatmapDrawn = true;

  // Render Shot Log
  shotsListEl.innerHTML = "";
  matchData.shots.forEach((s, idx) => {
    const pInfo = playerMap[s.player_id] || { name: s.player_id };
    const stKey = inferShotTypeClient(s, idx);
    const stMeta = SHOT_TYPE_VN[stKey] || SHOT_TYPE_VN.Drive;
    const isBest = bestShot && s.idx === bestShot.idx && s.speed_kmh;
    const btn = document.createElement("button");
    btn.className = "btn";
    btn.dataset.shotIdx = String(s.idx);
    btn.style.cssText = `text-align:left; padding:5px 8px; font-size:11px; display:flex; align-items:center; justify-content:space-between; border-color:${
      isBest ? "var(--border-strong)" : "var(--border)"
    };`;
    btn.innerHTML = `
      <span>
        <b>#${s.idx}</b> <span style="color:var(--text-muted);">${(s.frame / fps).toFixed(1)}s</span>
        <span style="color:var(--text-main); font-weight:500; margin-left:3px;">${pInfo.name}</span>
        <span class="shot-badge">${stMeta.label}</span>
      </span>
      <span style="font-family:var(--font-num); font-size:13px; font-weight:700; color:var(--text-main);">
        ${s.speed_kmh ? Math.round(s.speed_kmh) : "--"} km/h
      </span>
    `;
    btn.addEventListener("click", () => window.__jumpToShot(s.idx));
    shotsListEl.appendChild(btn);
  });
}

window.__jumpToShot = async (shotIdx) => {
  const shot = matchData.shots.find((s) => s.idx === Number(shotIdx));
  if (!shot) return;
  setCalibOverlayActive(false);
  const targetSec = shot.frame / matchData.video.fps;
  await window.__seekToTime(targetSec);
};

btnDeleteData?.addEventListener("click", async () => {
  window.__dataDeleted = true;
  renderReactButton(btnDeleteData, "check", "Đã xóa", 13);
  await fetch("/api/match", { method: "DELETE" });
  matchData = {
    empty: true,
    match_id: "empty",
    video: { width: 1280, height: 720, fps: 30, total_frames: 0, duration_sec: 0 },
    court: { mode: "doubles", dims_m: { width: 6.1, length: 13.4, net_y: 6.7 }, calib_points: [] },
    players: [],
    frames: [],
    shots: [],
    rallies: [],
    summary: {},
  };
  window.__matchData = matchData;
  video.pause();
  video.src = "";
  video.removeAttribute("src");
  if (emptyStageOverlay) emptyStageOverlay.style.display = "flex";
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  setCalibOverlayActive(false);
  if (btnProcess) {
    btnProcess.disabled = true;
    btnProcess.classList.remove("highlight-ready");
  }
  showDockTab("setup");
  if (uploadStatusEl) {
    uploadStatusEl.textContent = "Đã xóa dữ liệu. Hãy tải video mới lên để bắt đầu.";
    uploadStatusEl.style.color = "#a1a1aa";
  }
  setTimeout(() => renderReactButton(btnDeleteData, "trash", "", 13), 2000);
});

// ============================================================================
// UI CONTROLS, STREAMING UPLOAD & LIVE AI PIPELINE POLLING
// ============================================================================
function showDockTab(which) {
  const isSum = which === "summary";
  tabBtnSetup?.classList.toggle("active", !isSum);
  tabBtnSummary?.classList.toggle("active", isSum);
  setupPanel.style.display = isSum ? "none" : "grid";
  summaryPanel.style.display = isSum ? "grid" : "none";
  if (isSum) renderSummaryPanel();
}

tabBtnSetup?.addEventListener("click", () => showDockTab("setup"));
tabBtnSummary?.addEventListener("click", () => showDockTab("summary"));

navHud?.addEventListener("click", () => {
  [navHud, navSetup, navSummary].forEach((b) => b?.classList.remove("active"));
  navHud.classList.add("active");
  studioDock.classList.remove("mobile-open");
  setCalibOverlayActive(false);
});
navSetup?.addEventListener("click", () => {
  [navHud, navSetup, navSummary].forEach((b) => b?.classList.remove("active"));
  navSetup.classList.add("active");
  studioDock.classList.add("mobile-open");
  showDockTab("setup");
  setCalibOverlayActive(true);
});
navSummary?.addEventListener("click", () => {
  [navHud, navSetup, navSummary].forEach((b) => b?.classList.remove("active"));
  navSummary.classList.add("active");
  studioDock.classList.add("mobile-open");
  showDockTab("summary");
  setCalibOverlayActive(false);
});

btnToggleCalib?.addEventListener("click", () => setCalibOverlayActive(!isCalibMode));
btnAutoCalib?.addEventListener("click", () => window.__resetCalibValid());
btnAutoAiSetup?.addEventListener("click", async () => {
  btnAutoAiSetup.disabled = true;
  renderReactButton(btnAutoAiSetup, "loader", "Đang dò...", 13);
  calibStatusEl.textContent = "Đang tự động quét nhiều khung hình để nhận diện sân & VĐV...";
  calibStatusEl.style.color = "#a1a1aa";
  try {
    const vidFps = (window.__matchData?.video?.fps) || 30.0;
    const curFrame = Math.round((video?.currentTime || 0) * vidFps);
    const res = await fetch("/api/auto-setup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: modeSelect.value,
        useUploadedVideo: hasUploadedVideo,
        currentFrame: curFrame > 0 ? curFrame : undefined,
      }),
    });
    const resText = await res.text();
    let data;
    try {
      data = JSON.parse(resText);
    } catch {
      throw new Error(`Lỗi máy chủ (${res.status}): ${resText.slice(0, 80)}`);
    }
    if (!res.ok || !data.ok) throw new Error(data.error || "Không tự động nhận diện được");
    if (Array.isArray(data.calib_points) && data.calib_points.length === 6) {
      window.__calibState.points = data.calib_points;
    }
    if (Array.isArray(data.initial_players) && data.initial_players.length > 0) {
      window.__assignedPlayers = data.initial_players.map((p) => ({
        id: p.id,
        name: p.name,
        team: p.team,
        px: p.click_px,
      }));
      renderPlayerEditRows();
    }
    if (data.best_frame_idx && data.best_frame_idx > 0 && video && video.duration && video.currentTime < 0.1) {
      video.currentTime = data.best_frame_idx / vidFps;
    }
    setCalibOverlayActive(true);
    btnProcess.disabled = false;
    const frameNote = data.best_frame_idx ? ` (khung hình ${data.best_frame_idx})` : "";
    calibStatusEl.textContent = `Đã tự động canh 6 điểm sân${frameNote} và ${window.__assignedPlayers.length} VĐV. Bấm "Chạy phân tích AI".`;
    calibStatusEl.style.color = "#fafafa";
  } catch (err) {
    window.__resetCalibValid();
    setCalibOverlayActive(true);
    calibStatusEl.textContent = `Đã đặt khung 6 điểm chuẩn (${err.message || err})`;
  } finally {
    btnAutoAiSetup.disabled = false;
    renderReactButton(btnAutoAiSetup, "wand", "Tự động dò", 13);
  }
});
btnClearCalib?.addEventListener("click", () => {
  window.__calibState.points = [];
  window.__assignedPlayers = [];
  renderPlayerEditRows();
  setCalibOverlayActive(true);
});

modeSelect.addEventListener("change", () => {
  const targets = getTargetCourtCoords(modeSelect.value);
  window.__calibState.points.forEach((p, idx) => {
    if (targets[idx]) p.court_m = targets[idx];
  });
  renderCalibOverlay();
});

btnPlayPause?.addEventListener("click", () => {
  if (isCalibMode) setCalibOverlayActive(false);
  if (video.paused) {
    video.muted = false;
    video.play().catch((err) => {
      console.warn("Unmuted playback restricted, retrying muted:", err);
      video.muted = true;
      video.play().catch(() => {});
    });
    renderReactButton(btnPlayPause, "pause", "", 15);
    syncAudioUI();
  } else {
    video.pause();
    renderReactButton(btnPlayPause, "play", "", 15);
  }
});

function seekRelativeSec(deltaSec) {
  const fps = matchData?.video?.fps || 30;
  const maxDur = video.duration && Number.isFinite(video.duration) ? video.duration : (matchData?.video?.duration_sec || 15);
  const nextSec = Math.max(0, Math.min(maxDur, (video.currentTime || 0) + deltaSec));
  video.currentTime = nextSec;
  const fIdx = Math.round(nextSec * fps);
  if (isCalibMode) renderCalibOverlay();
  else renderFrame(fIdx);
}

btnSeekBack?.addEventListener("click", () => seekRelativeSec(-3));
btnSeekFwd?.addEventListener("click", () => seekRelativeSec(3));

timelineSlider?.addEventListener("pointerdown", () => {
  isScrubbing = true;
});
window.addEventListener("pointerup", () => {
  if (isScrubbing) isScrubbing = false;
});
timelineSlider?.addEventListener("input", (e) => {
  isScrubbing = true;
  const fps = matchData?.video?.fps || 30;
  const fIdx = Number(e.target.value);
  video.pause();
  if (btnPlayPause) renderReactButton(btnPlayPause, "play", "", 15);
  video.currentTime = fIdx / fps;
  if (isCalibMode) renderCalibOverlay();
  else renderFrame(fIdx);
});
timelineSlider?.addEventListener("change", (e) => {
  isScrubbing = false;
  const fps = matchData?.video?.fps || 30;
  const fIdx = Number(e.target.value);
  video.currentTime = fIdx / fps;
  if (isCalibMode) renderCalibOverlay();
  else renderFrame(fIdx);
});

function syncAudioUI() {
  const isMuted = video.muted || video.volume === 0;
  if (btnMute) renderReactButton(btnMute, isMuted ? "volumeOff" : "volumeOn", "", 15);
  if (audioStateLabel) {
    audioStateLabel.textContent = isMuted ? "Tắt tiếng" : `${Math.round(video.volume * 100)}%`;
  }
}

window.__toggleMute = (forceMute) => {
  video.muted = typeof forceMute === "boolean" ? forceMute : !video.muted;
  if (!video.muted && video.volume === 0) {
    video.volume = 0.8;
    if (volumeSlider) volumeSlider.value = "80";
  }
  syncAudioUI();
  return !video.muted;
};

btnMute?.addEventListener("click", () => {
  window.__toggleMute();
});

volumeSlider?.addEventListener("input", (e) => {
  const v = Math.max(0, Math.min(1, Number(e.target.value) / 100));
  video.volume = v;
  video.muted = v === 0;
  syncAudioUI();
});

function renderScoreUI() {
  const sc = scoreManager.state;
  if (scoreDisplay) scoreDisplay.textContent = `${sc.teamA} - ${sc.teamB}`;
  if (setDisplay) setDisplay.textContent = `Set: ${sc.setA} - ${sc.setB} · Giao: Đội ${sc.serving}`;
  if (dockScoreA) dockScoreA.textContent = String(sc.teamA);
  if (dockScoreB) dockScoreB.textContent = String(sc.teamB);
  if (scoreHistoryList) {
    scoreHistoryList.innerHTML = "";
    sc.history.slice(-12).forEach((item) => {
      const chip = document.createElement("button");
      chip.className = "btn";
      chip.style.cssText = "padding:2px 6px; font-size:10px;";
      chip.textContent = `${item.team} (${item.scoreA}-${item.scoreB}) @${item.timeSec.toFixed(1)}s`;
      chip.title = "Tua lại thời điểm ghi điểm";
      chip.addEventListener("click", () => {
        window.__seekToTime(item.timeSec);
      });
      scoreHistoryList.appendChild(chip);
    });
  }
  if (!isCalibMode) renderFrame(window.__currentFrameIdx || 0);
}

window.__addMatchPoint = (team) => {
  manualScoreOverride = true;
  const fIdx = window.__currentFrameIdx || 0;
  const tSec = video.currentTime || (matchData ? fIdx / matchData.video.fps : 0);
  scoreManager.addPoint(team, fIdx, tSec);
  renderScoreUI();
  return scoreManager.state;
};

window.__undoMatchPoint = () => {
  manualScoreOverride = true;
  scoreManager.undo();
  renderScoreUI();
  return scoreManager.state;
};

window.__resetMatchScore = () => {
  manualScoreOverride = false;
  lastAutoRallyId = 0;
  scoreManager.reset();
  renderScoreUI();
  return scoreManager.state;
};

btnScoreA?.addEventListener("click", () => window.__addMatchPoint("A"));
btnScoreB?.addEventListener("click", () => window.__addMatchPoint("B"));
btnDockScoreA?.addEventListener("click", () => window.__addMatchPoint("A"));
btnDockScoreB?.addEventListener("click", () => window.__addMatchPoint("B"));
btnScoreUndo?.addEventListener("click", () => window.__undoMatchPoint());
btnScoreReset?.addEventListener("click", () => window.__resetMatchScore());

window.addEventListener("keydown", (e) => {
  const tag = (e.target?.tagName || "").toUpperCase();
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (e.code === "Space") {
    e.preventDefault();
    btnPlayPause?.click();
  } else if (e.code === "ArrowLeft") {
    e.preventDefault();
    seekRelativeSec(-1);
  } else if (e.code === "ArrowRight") {
    e.preventDefault();
    seekRelativeSec(1);
  } else if (e.key === "a" || e.key === "A") {
    window.__addMatchPoint("A");
  } else if (e.key === "b" || e.key === "B") {
    window.__addMatchPoint("B");
  } else if (e.key === "z" || e.key === "Z") {
    window.__undoMatchPoint();
  }
});

let speedIdx = 0;
const SPEEDS = [1.0, 0.5, 0.25];
btnSpeed?.addEventListener("click", () => {
  speedIdx = (speedIdx + 1) % SPEEDS.length;
  video.playbackRate = SPEEDS[speedIdx];
  renderReactButton(btnSpeed, "speed", `${SPEEDS[speedIdx]}x`, 13);
});

const btnReplay = document.getElementById("btn-replay");
btnReplay?.addEventListener("click", () => {
  if (!matchData) return;
  const currT = video.currentTime || 0;
  const targetT = Math.max(0, currT - 2.5);
  video.currentTime = targetT;
  video.playbackRate = 0.35;
  if (btnSpeed) renderReactButton(btnSpeed, "speed", "0.35x", 13);
  video.play().catch(() => {});
  if (btnPlayPause) renderReactButton(btnPlayPause, "pause", "", 15);
});

// Instant Local Video Preview + Streaming Upload + Auto Court & Player Setup
function processSelectedVideoFile(file) {
  if (!file) return;

  if (emptyStageOverlay) emptyStageOverlay.style.display = "none";
  showDockTab("setup");

  const localBlobUrl = URL.createObjectURL(file);
  video.pause();
  video.src = localBlobUrl;
  video.currentTime = 0;

  if (btnProcess) {
    btnProcess.disabled = true;
    btnProcess.classList.remove("highlight-ready");
  }

  uploadProgTrack.style.display = "block";
  uploadProgFill.style.width = "4%";
  uploadStatusEl.textContent = `Đang tải video lên máy chủ và tự động canh sân... (${file.name})`;
  uploadStatusEl.style.color = "#a1a1aa";

  const ext = file.name.includes(".") ? file.name.slice(file.name.lastIndexOf(".")) : ".mp4";
  const xhr = new XMLHttpRequest();
  xhr.open("POST", `/api/upload-video?ext=${encodeURIComponent(ext)}`);

  xhr.upload.onprogress = (ev) => {
    if (ev.lengthComputable) {
      const pct = Math.round((ev.loaded / ev.total) * 90);
      uploadProgFill.style.width = `${pct}%`;
      uploadStatusEl.textContent = `Đang tải video (${pct}%) & tự động canh 6 điểm sân...`;
    }
  };

  xhr.onload = () => {
    let data = null;
    try {
      data = JSON.parse(xhr.responseText);
    } catch {
      uploadStatusEl.textContent = "Lỗi phản hồi từ máy chủ.";
      uploadStatusEl.style.color = "#ef4444";
      return;
    }
    if (xhr.status !== 200 || !data.ok) {
      uploadStatusEl.textContent = `Lỗi tải video: ${data.error || xhr.status}`;
      uploadStatusEl.style.color = "#ef4444";
      return;
    }

    uploadProgFill.style.width = "100%";
    setTimeout(() => {
      uploadProgTrack.style.display = "none";
    }, 600);

    if (data.videoUrl) {
      video.src = data.videoUrl;
      video.currentTime = 0;
    }
    if (data.best_frame_idx && data.best_frame_idx > 0 && video && video.duration && video.currentTime < 0.1) {
      const vidFps = data.fps || 30.0;
      video.currentTime = data.best_frame_idx / vidFps;
    }
    videoMetaDim = { width: data.width, height: data.height };
    fitStageToVideo();

    if (Array.isArray(data.calib_points) && data.calib_points.length === 6) {
      window.__calibState.points = data.calib_points;
    } else {
      window.__resetCalibValid();
    }

    if (Array.isArray(data.initial_players) && data.initial_players.length > 0) {
      window.__assignedPlayers = data.initial_players.map((p) => ({
        id: p.id,
        name: p.name,
        team: p.team,
        px: p.click_px,
      }));
      renderPlayerEditRows();
    }

    hasUploadedVideo = true;
    setCalibOverlayActive(true);
    renderCalibOverlay();

    if (btnProcess) {
      btnProcess.disabled = false;
      btnProcess.classList.add("highlight-ready");
    }
    const transNote = data.transcoded ? ` (Đã chuẩn hóa ${data.codec || "H.264"})` : "";
    uploadStatusEl.textContent = `✓ Đã tự động canh sân (6 điểm) và nhận diện ${window.__assignedPlayers.length} VĐV${transNote}. Hãy kiểm tra các mốc trên màn hình; nếu đúng hãy nhấn "Chạy phân tích AI" để bắt đầu.`;
    uploadStatusEl.style.color = "#4ade80";
  };

  xhr.onerror = () => {
    uploadStatusEl.textContent = "Lỗi kết nối máy chủ local.";
    uploadStatusEl.style.color = "#ef4444";
  };

  xhr.send(file);
}

videoFileInput?.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) processSelectedVideoFile(file);
});

stageWrap?.addEventListener("dragover", (e) => {
  e.preventDefault();
  e.stopPropagation();
  stageWrap.style.outline = "2px dashed #fafafa";
});
stageWrap?.addEventListener("dragleave", (e) => {
  e.preventDefault();
  e.stopPropagation();
  stageWrap.style.outline = "none";
});
stageWrap?.addEventListener("drop", (e) => {
  e.preventDefault();
  e.stopPropagation();
  stageWrap.style.outline = "none";
  const file = e.dataTransfer?.files?.[0];
  if (file) processSelectedVideoFile(file);
});

btnCancelProcess?.addEventListener("click", async () => {
  btnCancelProcess.disabled = true;
  uploadStatusEl.textContent = "Đang dừng tiến trình AI...";
  try {
    await fetch("/api/cancel-process", { method: "POST" });
  } catch (err) {
    console.warn("Lỗi hủy:", err);
  }
});

btnProcess?.addEventListener("click", async () => {
  btnProcess.disabled = true;
  btnProcess.classList.remove("highlight-ready");
  if (btnCancelProcess) {
    btnCancelProcess.disabled = false;
    btnCancelProcess.style.display = "block";
  }
  const origLabel = btnProcess.textContent;
  btnProcess.textContent = "Đang chạy AI (10%)...";
  uploadProgTrack.style.display = "block";
  uploadProgFill.style.width = "10%";
  uploadStatusEl.textContent = "Đang khởi tạo mô hình AI...";
  uploadStatusEl.style.color = "#a1a1aa";

  const payload = {
    mode: modeSelect.value,
    max_frames: maxFramesSelect ? Number(maxFramesSelect.value) : 450,
    calib_points: window.__calibState.points,
    initial_players: window.__assignedPlayers.map((p, i) => ({
      id: p.id,
      name: p.name,
      team: p.team,
      color: PLAYER_COLORS[i % PLAYER_COLORS.length],
      click_px: p.px,
    })),
  };

  try {
    const startRes = await fetch("/api/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const startText = await startRes.text();
    let startJson;
    try {
      startJson = JSON.parse(startText);
    } catch {
      throw new Error("Mất kết nối tới máy chủ.");
    }
    if (!startRes.ok) throw new Error(startJson.error || "Không khởi chạy được pipeline");

    let pollFailures = 0;
    while (true) {
      await new Promise((r) => setTimeout(r, 600));
      let st;
      try {
        const stRes = await fetch("/api/process-status");
        const stText = await stRes.text();
        st = JSON.parse(stText);
        pollFailures = 0;
      } catch {
        pollFailures++;
        if (pollFailures > 6) {
          throw new Error("Mất kết nối máy chủ trong quá trình phân tích.");
        }
        continue;
      }
      uploadProgFill.style.width = `${st.progress || 15}%`;
      renderReactButton(btnProcess, "loader", `AI ${st.progress || 15}%...`, { size: 13 });
      if (st.message && (st.status === "PROCESSING" || st.status === "CANCELLED")) {
        uploadStatusEl.textContent = st.message;
      }
      if (st.status === "CANCELLED") {
        uploadStatusEl.textContent = "Đã hủy tiến trình AI.";
        uploadStatusEl.style.color = "#ef4444";
        renderReactButton(btnProcess, "cpu", origLabel, { size: 13 });
        btnProcess.disabled = false;
        if (btnCancelProcess) btnCancelProcess.style.display = "none";
        break;
      }
      if (st.status === "COMPLETED" && st.match) {
        matchData = st.match;
        window.__matchData = matchData;
        if (emptyStageOverlay) emptyStageOverlay.style.display = "none";
        videoMetaDim = { width: matchData.video.width, height: matchData.video.height };
        fitStageToVideo();
        setCalibOverlayActive(false);
        renderSummaryPanel();
        uploadStatusEl.textContent = `Hoàn tất: ${matchData.video.total_frames} frames · ${matchData.shots.length} cú chạm cầu.`;
        uploadStatusEl.style.color = "#fafafa";
        renderReactButton(btnProcess, "cpu", origLabel, { size: 13 });
        btnProcess.disabled = false;
        if (btnCancelProcess) btnCancelProcess.style.display = "none";
        video.currentTime = 0;
        video.play().catch(() => {});
        renderReactButton(btnPlayPause, "pause", "", { size: 15, title: "Tạm dừng" });
        break;
      }
      if (st.status === "FAILED") {
        throw new Error(st.error || "Pipeline thất bại");
      }
    }
  } catch (err) {
    uploadStatusEl.textContent = `Lỗi xử lý AI: ${err.message || err}`;
    uploadStatusEl.style.color = "#ef4444";
    renderReactButton(btnProcess, "cpu", origLabel, { size: 13 });
    btnProcess.disabled = false;
    if (btnCancelProcess) btnCancelProcess.style.display = "none";
  }
});

// ============================================================================
// INITIALIZE
// ============================================================================
async function init() {
  const tabParam = new URLSearchParams(window.location.search).get("tab");
  try {
    const res = await fetch("/api/match");
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    matchData = await res.json();
  } catch (err) {
    if (uploadStatusEl) {
      uploadStatusEl.textContent = `Lỗi tải dữ liệu: ${err.message || err}`;
      uploadStatusEl.style.color = "#ef4444";
    }
    return;
  }

  window.__matchData = matchData;

  if (matchData.empty) {
    if (emptyStageOverlay) emptyStageOverlay.style.display = "flex";
    if (uploadStatusEl) {
      uploadStatusEl.textContent = "Chưa có video. Hãy tải tệp MP4/MOV lên để bắt đầu.";
      uploadStatusEl.style.color = "#a1a1aa";
    }
    if (btnProcess) {
      btnProcess.disabled = true;
      btnProcess.classList.remove("highlight-ready");
    }
    if (btnCancelProcess) btnCancelProcess.style.display = "none";
    video.pause();
    video.src = "";
    video.removeAttribute("src");
    setCalibOverlayActive(false);
    fitStageToVideo();
    showDockTab("setup");
    return;
  }

  if (emptyStageOverlay) emptyStageOverlay.style.display = "none";
  videoMetaDim = { width: matchData.video?.width || 1280, height: matchData.video?.height || 720 };

  if (matchData.match_id?.startsWith("mock_")) {
    video.src = "/mock_video.webm";
    video.muted = true;
  } else {
    video.src = "/uploaded_input.mp4";
    hasUploadedVideo = true;
    video.muted = false;
    video.volume = 1.0;
    if (uploadStatusEl) {
      uploadStatusEl.textContent = `Đang mở video đã phân tích (${matchData.video.width}×${matchData.video.height}, ${matchData.video.fps}fps, ${matchData.shots?.length || 0} cú chạm).`;
    }
    if (tabParam !== "setup") {
      if (Array.isArray(matchData.court?.calib_points) && matchData.court.calib_points.length === 6) {
        window.__calibState.points = matchData.court.calib_points.map((pt) => ({
          px: [...pt.px],
          court_m: [...pt.court_m],
        }));
      }
      const f0 = matchData.frames?.[0]?.players || {};
      if (Array.isArray(matchData.players) && matchData.players.length > 0) {
        window.__assignedPlayers = matchData.players
          .map((p) => {
            const pf = f0[p.id];
            return pf && pf.foot_px ? { id: p.id, name: p.name, team: p.team, px: [...pf.foot_px] } : null;
          })
          .filter(Boolean);
        renderPlayerEditRows();
      }
      renderCalibOverlay();
    }
  }

  fitStageToVideo();
  if (volumeSlider) volumeSlider.value = String(Math.round(video.volume * 100));
  syncAudioUI();
  startSyncLoop();
  renderSummaryPanel();

  if (tabParam === "setup") {
    studioDock.classList.add("mobile-open");
    showDockTab("setup");
    setCalibOverlayActive(true);
  } else if (tabParam === "summary") {
    studioDock.classList.add("mobile-open");
    renderFrame(90);
    showDockTab("summary");
    setCalibOverlayActive(false);
  } else {
    renderFrame(0);
  }
}

init();
