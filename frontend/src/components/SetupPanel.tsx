import React from "react";
import { Eye, EyeOff, Grid3X3, Loader2, Play, RefreshCw, Square, Trash2, WandSparkles } from "lucide-react";
import { PLAYER_DISTINCT_COLORS } from "../lib/matchAnalytics";
import { Card } from "./ui";

export interface AssignedPlayerDraft {
  id: string;
  name: string;
  team: "A" | "B";
  px: [number, number];
}

export function SetupPanel({
  mode,
  onModeChange,
  maxFrames,
  onMaxFramesChange,
  startFromCurrent,
  onStartFromCurrentChange,
  currentVideoFrame,
  sessionTitle,
  onSessionTitleChange,
  hasVideo,
  isUploading,
  isCalibMode,
  onToggleCalib,
  onAutoDetect,
  isAutoDetecting,
  onResetStandardFrame,
  onClearCalib,
  calibPointsCount,
  reprojErrorM,
  calibStatusText,
  calibStatusTone,
  assignedPlayers,
  onUpdatePlayer,
  uploadStatusText,
  uploadStatusTone,
  uploadProgressPct,
  canProcess,
  isProcessHighlight,
  isProcessing,
  processButtonLabel,
  onStartProcess,
  onCancelProcess,
}: {
  mode: "doubles" | "singles";
  onModeChange: (m: "doubles" | "singles") => void;
  maxFrames: number;
  onMaxFramesChange: (v: number) => void;
  startFromCurrent: boolean;
  onStartFromCurrentChange: (v: boolean) => void;
  currentVideoFrame: number;
  sessionTitle: string;
  onSessionTitleChange: (t: string) => void;
  hasVideo: boolean;
  isUploading: boolean;
  isCalibMode: boolean;
  onToggleCalib: () => void;
  onAutoDetect: () => void;
  isAutoDetecting: boolean;
  onResetStandardFrame: () => void;
  onClearCalib: () => void;
  calibPointsCount: number;
  reprojErrorM: number;
  calibStatusText: string;
  calibStatusTone: "neutral" | "ok" | "error";
  assignedPlayers: AssignedPlayerDraft[];
  onUpdatePlayer: (idx: number, patch: Partial<AssignedPlayerDraft>) => void;
  uploadStatusText: string;
  uploadStatusTone: "neutral" | "ok" | "error";
  uploadProgressPct: number | null;
  canProcess: boolean;
  isProcessHighlight: boolean;
  isProcessing: boolean;
  processButtonLabel: string;
  onStartProcess: () => void;
  onCancelProcess: () => void;
}) {
  const playerDots = PLAYER_DISTINCT_COLORS;

  return (
    <div id="setup-panel" className="grid grid-cols-1 lg:grid-cols-3 gap-4">
      {/* 1. Session Info & Status (single upload stays in the video stage above) */}
      <Card className="p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">1. Thông tin buổi tập</h3>
          {hasVideo && !isUploading && !isProcessing ? (
            <label
              htmlFor="video-file-input"
              className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium text-emerald-700 bg-emerald-50 hover:bg-emerald-100 border border-emerald-200 rounded-md cursor-pointer"
            >
              <RefreshCw className="w-3 h-3" /> Đổi video
            </label>
          ) : (
            <span className="text-[11px] font-medium text-slate-500 bg-slate-100 px-2 py-0.5 rounded">MP4 / MOV</span>
          )}
        </div>

        <div className="flex flex-col gap-1">
          <label htmlFor="session-title-input" className="text-xs font-medium text-slate-600">
            Tên buổi tập / trận đấu
          </label>
          <input
            id="session-title-input"
            type="text"
            value={sessionTitle}
            onChange={(e) => onSessionTitleChange(e.target.value)}
            placeholder="Ví dụ: Đánh đôi tối Thứ 5"
            className="w-full text-xs bg-white border border-slate-200 rounded-lg px-2.5 py-2 text-slate-800 focus:outline-none focus:border-emerald-500"
          />
        </div>

        {isProcessing && uploadProgressPct !== null ? (
          <div className="h-1.5 w-full bg-slate-100 rounded-full overflow-hidden">
            <div
              className="h-full bg-emerald-600 transition-all duration-200"
              style={{ width: `${uploadProgressPct}%` }}
            />
          </div>
        ) : null}

        <div
          id="upload-status"
          className={`text-xs leading-relaxed mt-auto ${
            uploadStatusTone === "error"
              ? "text-red-600 font-medium"
              : uploadStatusTone === "ok"
                ? "text-emerald-700 font-medium"
                : "text-slate-600"
          }`}
        >
          {uploadStatusText}
        </div>
      </Card>

      {/* 2. Court Calibration */}
      <Card className="p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">2. Khung sân (6 điểm)</h3>
          <button
            id="btn-toggle-calib"
            type="button"
            onClick={onToggleCalib}
            className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-lg border border-slate-200"
          >
            {isCalibMode ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
            {isCalibMode ? "Xem trận" : "Lưới sân"}
          </button>
        </div>

        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="text-slate-600 font-medium">Chế độ sân</span>
          <select
            id="court-mode"
            value={mode}
            onChange={(e) => onModeChange(e.target.value === "singles" ? "singles" : "doubles")}
            className="bg-white border border-slate-200 rounded-lg px-2.5 py-1.5 text-slate-800"
          >
            <option value="doubles">Đánh đôi (6.1m × 13.4m)</option>
            <option value="singles">Đánh đơn (5.18m × 13.4m)</option>
          </select>
        </div>

        <div className="flex items-center gap-2">
          <button
            id="btn-auto-ai-setup"
            type="button"
            disabled={isAutoDetecting}
            onClick={onAutoDetect}
            className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg disabled:opacity-60"
          >
            {isAutoDetecting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <WandSparkles className="w-3.5 h-3.5" />}
            {isAutoDetecting ? "Đang dò..." : "Tự động dò"}
          </button>
          <button
            id="btn-auto-calib"
            type="button"
            onClick={onResetStandardFrame}
            className="inline-flex items-center gap-1 px-2.5 py-2 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-lg border border-slate-200"
          >
            <Grid3X3 className="w-3.5 h-3.5" /> Khung chuẩn
          </button>
          <button
            id="btn-clear-calib"
            type="button"
            onClick={onClearCalib}
            aria-label="Xóa điểm khung sân"
            className="inline-flex items-center justify-center p-2 text-xs bg-slate-100 hover:bg-red-50 hover:text-red-600 text-slate-700 rounded-lg border border-slate-200"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>

        <div
          id="calib-status"
          className={`text-xs leading-relaxed ${
            calibStatusTone === "error"
              ? "text-red-600 font-medium"
              : calibStatusTone === "ok"
                ? "text-emerald-700 font-medium"
                : "text-slate-600"
          }`}
        >
          {calibStatusText || `Điểm: ${calibPointsCount}/6 · Độ lệch: ${reprojErrorM.toFixed(2)}m`}
        </div>
      </Card>

      {/* 3. Players & Run */}
      <Card className="p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">3. Người chơi &amp; Phân tích</h3>
          <span id="assign-status" className="text-xs font-medium text-slate-600">
            Đã gán: {assignedPlayers.length}
          </span>
        </div>

        <div id="player-edit-list" className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          {assignedPlayers.map((ap, idx) => (
            <div key={ap.id} className="flex items-center gap-1.5 bg-slate-50 border border-slate-200 rounded-lg px-2 py-1">
              <span
                className="w-2.5 h-2.5 rounded-full shrink-0"
                style={{ backgroundColor: playerDots[idx % playerDots.length] }}
              />
              <input
                type="text"
                value={ap.name}
                onChange={(e) => onUpdatePlayer(idx, { name: e.target.value })}
                className="flex-1 min-w-0 text-xs bg-transparent text-slate-900 focus:outline-none"
              />
              <select
                value={ap.team}
                onChange={(e) => onUpdatePlayer(idx, { team: e.target.value === "B" ? "B" : "A" })}
                className="text-[11px] bg-white border border-slate-200 rounded px-1 py-0.5 text-slate-700"
              >
                <option value="A">Đội A</option>
                <option value="B">Đội B</option>
              </select>
            </div>
          ))}
        </div>

        <div className="flex flex-col gap-2 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="text-slate-600 font-medium">Bắt đầu từ</span>
            <select
              id="start-frame-mode"
              value={startFromCurrent ? "current" : "start"}
              onChange={(e) => onStartFromCurrentChange(e.target.value === "current")}
              className="bg-white border border-slate-200 rounded-lg px-2.5 py-1.5 text-slate-800"
            >
              <option value="current">Từ khung hình đang xem (#{currentVideoFrame})</option>
              <option value="start">Từ đầu video (#0)</option>
            </select>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="text-slate-600 font-medium">Độ dài phân tích</span>
            <select
              id="max-frames-select"
              value={maxFrames}
              onChange={(e) => onMaxFramesChange(Number(e.target.value))}
              className="bg-white border border-slate-200 rounded-lg px-2.5 py-1.5 text-slate-800"
            >
              <option value={180}>~6 giây (180 khung)</option>
              <option value={300}>~10 giây (300 khung)</option>
              <option value={450}>~15 giây (450 khung)</option>
              <option value={900}>~30 giây (900 khung)</option>
              <option value={1800}>~1 phút (1.800 khung)</option>
              <option value={0}>Toàn bộ video</option>
            </select>
          </div>
        </div>

        <div className="flex items-center gap-2 mt-auto">
          <button
            id="btn-process"
            type="button"
            disabled={!canProcess || isProcessing}
            onClick={onStartProcess}
            className={`flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold rounded-xl transition ${
              isProcessHighlight ? "highlight-ready" : ""
            } ${
              !canProcess || isProcessing
                ? "bg-slate-200 text-slate-500 cursor-not-allowed"
                : "bg-emerald-600 hover:bg-emerald-700 text-white"
            }`}
          >
            {isProcessing ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            {processButtonLabel}
          </button>
          {isProcessing ? (
            <button
              id="btn-cancel-process"
              type="button"
              onClick={onCancelProcess}
              className="inline-flex items-center gap-1 px-3 py-2.5 text-xs font-medium text-red-600 bg-red-50 hover:bg-red-100 border border-red-200 rounded-xl"
            >
              <Square className="w-3.5 h-3.5" /> Hủy
            </button>
          ) : null}
        </div>
      </Card>
    </div>
  );
}
