import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import {
  LuPlay,
  LuPause,
  LuRotateCcw,
  LuRotateCw,
  LuVolume2,
  LuVolumeX,
  LuGauge,
  LuRewind,
  LuUndo2,
  LuRefreshCw,
  LuUpload,
  LuSparkles,
  LuWandSparkles,
  LuGrid3X3,
  LuTrash2,
  LuCpu,
  LuSquare,
  LuEye,
  LuEyeOff,
  LuSlidersHorizontal,
  LuChartBar,
  LuZap,
  LuAward,
  LuFlame,
  LuVideo,
  LuUsers,
  LuCheck,
  LuLoader,
} from "react-icons/lu";

const ICONS = {
  play: LuPlay,
  pause: LuPause,
  seekBack: LuRotateCcw,
  seekFwd: LuRotateCw,
  volumeOn: LuVolume2,
  volumeOff: LuVolumeX,
  speed: LuGauge,
  replay: LuRewind,
  undo: LuUndo2,
  reset: LuRefreshCw,
  upload: LuUpload,
  sparkles: LuSparkles,
  wand: LuWandSparkles,
  grid: LuGrid3X3,
  trash: LuTrash2,
  cpu: LuCpu,
  stop: LuSquare,
  eye: LuEye,
  eyeOff: LuEyeOff,
  sliders: LuSlidersHorizontal,
  chart: LuChartBar,
  zap: LuZap,
  award: LuAward,
  flame: LuFlame,
  video: LuVideo,
  users: LuUsers,
  check: LuCheck,
  loader: LuLoader,
};

const rootsMap = new Map();

function getOrCreateRoot(el) {
  if (!el) return null;
  let root = rootsMap.get(el);
  if (!root) {
    el.innerHTML = "";
    root = createRoot(el);
    rootsMap.set(el, root);
  }
  return root;
}

export function renderReactButton(elOrId, iconKey, label = "", size = 14) {
  const el = typeof elOrId === "string" ? document.getElementById(elOrId) : elOrId;
  if (!el) return;
  const IconComp = ICONS[iconKey];
  const root = getOrCreateRoot(el);
  if (!root) return;
  flushSync(() => {
    root.render(
      <span style={{ display: "inline-flex", alignItems: "center", justifyContent: "center", gap: label ? "5px" : "0" }}>
        {IconComp ? <IconComp size={size} /> : null}
        {label ? <span>{label}</span> : null}
      </span>
    );
  });
}

export function initReactIconsUI() {
  // Transport & playback icon buttons
  renderReactButton("btn-play-pause", "play", "", 15);
  renderReactButton("btn-seek-back", "seekBack", "3s", 13);
  renderReactButton("btn-seek-fwd", "seekFwd", "3s", 13);
  renderReactButton("btn-mute", "volumeOff", "", 15);
  renderReactButton("btn-speed", "speed", "1.0x", 13);
  renderReactButton("btn-replay", "replay", "", 14);

  // Score quick actions (pure icon buttons)
  renderReactButton("btn-score-undo", "undo", "", 13);
  renderReactButton("btn-score-reset", "reset", "", 13);

  // Mobile nav tabs
  renderReactButton("nav-hud", "eye", "HUD", 12);
  renderReactButton("nav-setup", "sliders", "Sân", 12);
  renderReactButton("nav-summary", "chart", "Số liệu", 12);

  // Bottom Studio Dock header & tabs
  renderReactButton("brand-heading", "sparkles", "CourtVision", 15);
  renderReactButton("tab-btn-setup", "sliders", "Thiết Lập", 13);
  renderReactButton("tab-btn-summary", "chart", "Thống Kê", 13);

  // Setup cards & actions
  renderReactButton("title-video-input", "video", "1. Video đầu vào", 13);
  renderReactButton("upload-dropzone-title", "upload", "Chọn tệp video từ máy", 14);
  renderReactButton("title-court-calib", "grid", "2. Hiệu chuẩn sân (6 điểm)", 13);
  renderReactButton("btn-toggle-calib", "eye", "Lưới sân", 12);
  renderReactButton("btn-auto-ai-setup", "wand", "Tự động dò", 13);
  renderReactButton("btn-auto-calib", "grid", "Khung chuẩn", 13);
  renderReactButton("btn-clear-calib", "trash", "", 13);

  renderReactButton("title-players-ai", "users", "3. Vận động viên & AI", 13);
  renderReactButton("btn-process", "cpu", "Chạy phân tích AI", 14);
  renderReactButton("btn-cancel-process", "stop", "", 13);

  // Summary cards & actions
  renderReactButton("title-best-shot", "zap", "Cú chạm tốc độ cao nhất", 13);
  renderReactButton("title-player-stats", "award", "Số liệu vận động viên", 13);
  renderReactButton("btn-delete-data", "trash", "", 13);
  renderReactButton("title-heatmap-shots", "flame", "Bản đồ nhiệt & Nhật ký chạm cầu", 13);
}

