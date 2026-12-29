import React from "react";
import {
  ArrowLeft,
  ArrowRight,
  Calendar,
  Loader2,
  Pencil,
  Play,
  RefreshCw,
  Square,
  Trash2,
  User,
  Users,
} from "lucide-react";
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
  autoDetectedMode = null,
  sessionTitle,
  onSessionTitleChange,
  sessionDate,
  onSessionDateChange,
  hasVideo,
  isUploading,
  onAutoDetect,
  isAutoDetecting,
  assignedPlayers,
  onUpdatePlayer,
  onRemovePlayer,
  onResetPlayersAtFrame,
  uploadStatusText,
  uploadStatusTone,
  uploadProgressPct,
  canProcess,
  isProcessHighlight,
  isProcessing,
  anchorOutside,
  onStartProcess,
  onCancelProcess,
  onGoBackUpload,
  compactEmptyMode = false,
}: {
  mode: "doubles" | "singles";
  onModeChange: (m: "doubles" | "singles") => void;
  autoDetectedMode?: "singles" | "doubles" | null;
  sessionTitle: string;
  onSessionTitleChange: (t: string) => void;
  sessionDate?: string;
  onSessionDateChange?: (d: string) => void;
  hasVideo: boolean;
  isUploading: boolean;
  isCalibMode?: boolean;
  onToggleCalib?: () => void;
  onAutoDetect: () => void;
  isAutoDetecting: boolean;
  onResetStandardFrame?: () => void;
  onClearCalib?: () => void;
  calibPointsCount?: number;
  reprojErrorM?: number;
  calibStatusText?: string;
  calibStatusTone?: "neutral" | "ok" | "error";
  assignedPlayers: AssignedPlayerDraft[];
  onUpdatePlayer: (idx: number, patch: Partial<AssignedPlayerDraft>) => void;
  onRemovePlayer?: (idx: number) => void;
  onResetPlayersAtFrame?: () => void;
  uploadStatusText: string;
  uploadStatusTone: "neutral" | "ok" | "error";
  uploadProgressPct: number | null;
  canProcess: boolean;
  isProcessHighlight: boolean;
  isProcessing: boolean;
  anchorOutside: boolean;
  onStartProcess: () => void;
  onCancelProcess: () => void;
  onGoBackUpload?: () => void;
  compactEmptyMode?: boolean;
}) {
  const playerDots = PLAYER_DISTINCT_COLORS;
  const busy = isUploading || isAutoDetecting || isProcessing;
  const progress = uploadProgressPct;
  const statusText = uploadStatusText;
  const showError = !busy && uploadStatusTone === "error";
  const renderWorkflowStatus = () => (
    <div className={statusText || busy ? `rounded-lg px-3 py-2 text-xs leading-relaxed ${showError
      ? "bg-red-50 text-red-700" : busy ? "bg-slate-50 text-slate-700" : "text-slate-600"}` : "hidden"}>
      <div className="flex items-start justify-between gap-3">
        <div id="upload-status" role={showError ? "alert" : "status"}>{statusText}</div>
        {busy && progress !== null ? <span className="font-medium tabular-nums">{progress}%</span> : null}
        {busy && progress === null ? (
          <span role="progressbar" aria-label="Tiến độ tác vụ" className="shrink-0 text-red-600">
            <Loader2 aria-hidden="true" className="h-4 w-4 motion-safe:animate-spin" />
          </span>
        ) : null}
      </div>
      {busy && progress !== null ? (
        <progress aria-label="Tiến độ tác vụ" max={100} value={progress} className="mt-1.5 block h-1.5 w-full accent-red-600" />
      ) : null}
      {anchorOutside && !busy && !compactEmptyMode ? (
        <button type="button" onClick={onAutoDetect} className="mt-2 rounded-md border border-red-200 bg-white px-2.5 py-1.5 font-semibold hover:border-red-400">
          Dò lại trong đoạn
        </button>
      ) : null}
    </div>
  );

  // When on Upload Step 1 (empty state), keep status + hidden process button accessible
  if (compactEmptyMode) {
    return (
      <div id="setup-panel" className="flex flex-col gap-3">
        {renderWorkflowStatus()}
        <div>
          <button
            id="btn-process"
            type="button"
            disabled={!canProcess || busy}
            onClick={onStartProcess}
            className="hidden"
          >
            Phân tích video
          </button>
        </div>
      </div>
    );
  }

  return (
    <div id="setup-panel" className="flex flex-col gap-3">
      {/* Main Right-Column Card: SmashLog Step 2 Design */}
      <Card className="p-4 sm:p-5 flex flex-col gap-4">
        <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-base font-bold text-slate-900">Thiết lập thông tin trận đấu</h2>
            <p className="text-[11px] text-slate-500 mt-0.5">
              Hệ thống tự động nhận diện thể thức và vận động viên trong video
            </p>
          </div>
          {hasVideo && !isUploading && !isProcessing ? (
            <label
              htmlFor="video-file-input"
              className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-semibold text-red-700 bg-red-50 hover:bg-red-100 border border-red-200 rounded-lg cursor-pointer shrink-0"
            >
              <RefreshCw className="w-3 h-3" /> Đổi video
            </label>
          ) : null}
        </div>

        {/* Title & Date */}
        <div className="flex flex-col gap-3">
          <div className="flex flex-col gap-1">
            <label htmlFor="session-title-input" className="text-xs font-semibold text-slate-700">
              Tên trận đấu
            </label>
            <div className="relative">
              <input
                id="session-title-input"
                type="text"
                value={sessionTitle}
                onChange={(e) => onSessionTitleChange(e.target.value)}
                placeholder="Ví dụ: Giao hữu CLB - Trận bán kết"
                className="w-full text-xs bg-white border border-slate-200 rounded-xl pl-3 pr-8 py-2.5 text-slate-900 focus:outline-none focus:border-red-500"
              />
              <Pencil className="w-3.5 h-3.5 text-slate-400 absolute right-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            </div>
          </div>

          {onSessionDateChange ? (
            <div className="flex flex-col gap-1">
              <label htmlFor="session-date-input" className="text-xs font-semibold text-slate-700">
                Ngày thi đấu
              </label>
              <div className="relative">
                <input
                  id="session-date-input"
                  type="date"
                  value={sessionDate || ""}
                  onChange={(e) => onSessionDateChange(e.target.value)}
                  className="w-full text-xs bg-white border border-slate-200 rounded-xl px-3 py-2 text-slate-800 focus:outline-none focus:border-red-500"
                />
                <Calendar className="w-3.5 h-3.5 text-slate-400 absolute right-3 top-1/2 -translate-y-1/2 pointer-events-none hidden sm:block" />
              </div>
            </div>
          ) : null}

          {/* Singles vs Doubles Segmented Control + Auto-Detected Pill */}
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-700">Thể thức thi đấu</span>
              {autoDetectedMode ? (
                <span
                  id="auto-mode-badge"
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200"
                >
                  Tự nhận diện: {autoDetectedMode === "singles" ? "Đơn (1 vs 1)" : "Đôi (2 vs 2)"}
                </span>
              ) : null}
            </div>
            <div className="grid grid-cols-2 gap-1.5 bg-slate-100 p-1 rounded-xl border border-slate-200">
              <button
                type="button"
                data-mode-btn="singles"
                onClick={() => onModeChange("singles")}
                className={`inline-flex items-center justify-center gap-1.5 py-2 text-xs font-semibold rounded-lg transition ${
                  mode === "singles"
                    ? "bg-white text-red-700 border border-red-200 shadow-2xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                <User className="w-3.5 h-3.5" /> Đơn (1 vs 1)
              </button>
              <button
                type="button"
                data-mode-btn="doubles"
                onClick={() => onModeChange("doubles")}
                className={`inline-flex items-center justify-center gap-1.5 py-2 text-xs font-semibold rounded-lg transition ${
                  mode === "doubles"
                    ? "bg-white text-red-700 border border-red-200 shadow-2xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                <Users className="w-3.5 h-3.5" /> Đôi (2 vs 2)
              </button>
            </div>
            {/* Accessible <select id="court-mode"> kept in sync */}
            <select
              id="court-mode"
              aria-label="Chế độ sân"
              value={mode}
              onChange={(e) => onModeChange(e.target.value === "singles" ? "singles" : "doubles")}
              className="sr-only"
            >
              <option value="doubles">Đánh đôi (6.1m × 13.4m)</option>
              <option value="singles">Đánh đơn (5.18m × 13.4m)</option>
            </select>
          </div>
        </div>

        {/* Player List grouped by Đội A (Near) & Đội B (Far) */}
        <div className="flex flex-col gap-2 pt-1 border-t border-slate-100">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
              DANH SÁCH VẬN ĐỘNG VIÊN ({assignedPlayers.length}/{mode === "doubles" ? 4 : 2})
            </span>
            <div className="flex items-center gap-2">
              {onResetPlayersAtFrame && hasVideo ? (
                <button
                  id="btn-reset-players"
                  type="button"
                  disabled={busy}
                  onClick={onResetPlayersAtFrame}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-600 hover:text-red-600 disabled:opacity-50"
                  title="Xóa danh sách hiện tại để chấm lại VĐV trên khung hình đang xem"
                >
                  <RefreshCw className="w-3 h-3" />
                  Chấm lại VĐV
                </button>
              ) : null}
              {!anchorOutside ? <button
                id="btn-auto-ai-setup"
                type="button"
                disabled={busy}
                onClick={onAutoDetect}
                className="inline-flex items-center gap-1 text-[11px] font-semibold text-red-600 hover:text-red-700 disabled:opacity-50"
              >
                <Users className="w-3.5 h-3.5" />
                Nhận diện lại VĐV
              </button> : null}
            </div>
          </div>

          <div id="player-edit-list" className="flex flex-col gap-2">
            {assignedPlayers.map((ap, idx) => {
              const dotCol = playerDots[idx % playerDots.length];
              return (
                <div
                  key={ap.id}
                  className="flex flex-col gap-1.5 rounded-xl border border-slate-200 bg-slate-50/70 px-3 py-2"
                >
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <div className="flex items-center gap-1.5 font-semibold text-slate-700">
                      <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: dotCol }} />
                      <span
                        className={`px-2 py-0.5 rounded-md text-[10px] font-semibold ${
                          ap.team === "A" ? "bg-red-50 text-red-700" : "bg-slate-200/80 text-slate-700"
                        }`}
                      >
                        Đội {ap.team}
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <select
                        aria-label={`Đội của ${ap.name}`}
                        value={ap.team}
                        onChange={(e) => onUpdatePlayer(idx, { team: e.target.value === "B" ? "B" : "A" })}
                        className="text-[11px] bg-white border border-slate-200 rounded px-1.5 py-0.5 text-slate-700"
                      >
                        <option value="A">Đội A</option>
                        <option value="B">Đội B</option>
                      </select>
                      {onRemovePlayer ? (
                        <button
                          type="button"
                          onClick={() => onRemovePlayer(idx)}
                          aria-label={`Xóa ${ap.name}`}
                          className="p-1 text-slate-400 hover:text-red-600 rounded"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      ) : null}
                    </div>
                  </div>
                  <input
                    type="text"
                    value={ap.name}
                    onChange={(e) => onUpdatePlayer(idx, { name: e.target.value })}
                    className="w-full text-sm font-semibold bg-white border border-slate-200 rounded-lg px-2.5 py-1.5 text-slate-900 focus:outline-none focus:border-red-500"
                  />
                </div>
              );
            })}
            {assignedPlayers.length < (mode === "doubles" ? 4 : 2) ? (
              <p className="text-[11px] text-slate-500">
                Nhấp trực tiếp lên người chơi trên video để thêm hoặc kéo để chỉnh vị trí VĐV.
              </p>
            ) : null}
            <span id="assign-status" className="sr-only">
              Đã gán: {assignedPlayers.length}
            </span>
          </div>
        </div>

        {renderWorkflowStatus()}

        {/* Primary CTA */}
        <div className="flex flex-col gap-2 pt-1">
          <div className="flex items-center gap-2">
            <button
              id="btn-process"
              type="button"
              disabled={!canProcess || busy}
              onClick={onStartProcess}
              className={`flex-1 inline-flex items-center justify-center gap-2 px-4 py-3 text-xs font-bold rounded-xl transition ${
                isProcessHighlight && canProcess && !busy ? "highlight-ready" : ""
              } ${
                !canProcess || busy
                  ? "bg-slate-200 text-slate-500 cursor-not-allowed"
                  : "bg-red-600 hover:bg-red-700 text-white shadow-sm"
              }`}
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>Phân tích video</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
            {isProcessing ? (
              <button
                id="btn-cancel-process"
                type="button"
                onClick={onCancelProcess}
                className="inline-flex items-center gap-1 px-3 py-3 text-xs font-medium text-red-600 bg-red-50 hover:bg-red-100 border border-red-200 rounded-xl"
              >
                <Square className="w-3.5 h-3.5" /> Hủy
              </button>
            ) : null}
          </div>

          {onGoBackUpload && !isProcessing ? (
            <button
              type="button"
              onClick={onGoBackUpload}
              className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold text-slate-600 bg-slate-100 hover:bg-slate-200 rounded-xl transition"
            >
              <ArrowLeft className="w-3.5 h-3.5" /> Quay lại tải lên
            </button>
          ) : null}
        </div>
      </Card>
    </div>
  );
}
