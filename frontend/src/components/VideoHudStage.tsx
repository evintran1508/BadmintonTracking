import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Loader2,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  RefreshCw,
  Rewind,
  Undo2,
  Upload,
  Volume2,
  VolumeX,
  Gauge,
} from "lucide-react";
import type { CalibPoint, MatchDocument } from "../types/match";
import { PLAYER_DISTINCT_COLORS } from "../lib/matchAnalytics";
import { renderHudFrame, renderOutOfRangeHud, type HudLayerState } from "../lib/hudRenderer";
import { courtToPx, solveCourtCalibration } from "../lib/projection";
import type { ScoreState } from "../lib/scoreManager";
import type { AssignedPlayerDraft } from "./SetupPanel";

const PLAYER_COLORS = PLAYER_DISTINCT_COLORS;
const SPEEDS = [1.0, 0.5, 0.25];

export function VideoHudStage({
  videoRef,
  matchData,
  isEmpty,
  isUploading,
  uploadProgressPct,
  uploadStatusText,
  videoSrc,
  videoMetaDim,
  videoFps = 30,
  pendingSeekSec,
  onPendingSeekApplied,
  isCalibMode,
  calibPoints,
  assignedPlayers,
  mode,
  scoreState,
  onSetCalibPoints,
  onSetAssignedPlayers,
  onAddPoint,
  onUndoPoint,
  onResetScore,
  onSyncScoreAtFrame,
  onDropFile,
  onCurrentFrameChange,
}: {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  matchData: MatchDocument | null;
  isEmpty: boolean;
  isUploading: boolean;
  uploadProgressPct: number | null;
  uploadStatusText: string;
  videoSrc: string;
  videoMetaDim: { width: number; height: number };
  videoFps?: number;
  pendingSeekSec: number | null;
  onPendingSeekApplied?: () => void;
  isCalibMode: boolean;
  calibPoints: CalibPoint[];
  assignedPlayers: AssignedPlayerDraft[];
  mode: "doubles" | "singles";
  scoreState: ScoreState;
  onSetCalibPoints: (pts: CalibPoint[], gridDrawn: boolean, reprojErr: number) => void;
  onSetAssignedPlayers: (players: AssignedPlayerDraft[]) => void;
  onAddPoint: (team: "A" | "B", frameIdx: number, timeSec: number) => void;
  onUndoPoint: () => void;
  onResetScore: () => void;
  onSyncScoreAtFrame: (frameIdx: number) => void;
  onDropFile: (file: File) => void;
  onCurrentFrameChange?: (frameIdx: number) => void;
}) {
  const stageWrapRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const hudCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const calibCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [layers, setLayers] = useState<HudLayerState>({
    topBar: true,
    footRings: true,
    playerTags: true,
    lockOn: true,
    moveTable: true,
    courtMap: true,
  });
  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [volumePct, setVolumePct] = useState(100);
  const [speedIdx, setSpeedIdx] = useState(0);
  const [speedLabel, setSpeedLabel] = useState("1.0x");
  const [frameIdxState, setFrameIdxState] = useState(0);
  const [maxSliderIdx, setMaxSliderIdx] = useState(449);
  const [debugText, setDebugText] = useState("frame_idx: 0 (0.00s)");
  const [dragHover, setDragHover] = useState(false);

  const isScrubbingRef = useRef(false);
  const draggingHandleRef = useRef<{ type: "calib" | "player"; idx: number } | null>(null);
  const pendingSeekRef = useRef<number | null>(null);

  useEffect(() => {
    pendingSeekRef.current = pendingSeekSec;
    const vid = videoRef.current;
    if (vid && pendingSeekSec !== null && vid.readyState >= 1) {
      const fps = matchData?.video?.fps || videoFps || 30;
      vid.currentTime = pendingSeekSec;
      const fIdx = Math.round(pendingSeekSec * fps);
      window.__currentFrameIdx = fIdx;
      setFrameIdxState(fIdx);
      setDebugText(`frame_idx: ${fIdx} (${pendingSeekSec.toFixed(2)}s)`);
      pendingSeekRef.current = null;
      onPendingSeekApplied?.();
    }
  }, [pendingSeekSec, videoRef, matchData?.video?.fps, videoFps, onPendingSeekApplied]);

  const getVideoCoordSpace = useCallback(() => {
    return {
      vw: videoMetaDim.width || matchData?.video?.width || videoRef.current?.videoWidth || 1280,
      vh: videoMetaDim.height || matchData?.video?.height || videoRef.current?.videoHeight || 720,
    };
  }, [videoRef, videoMetaDim, matchData]);

  const fitStage = useCallback(() => {
    const stageEl = stageRef.current;
    const hud = hudCanvasRef.current;
    const calib = calibCanvasRef.current;
    const wrap = stageWrapRef.current;
    if (!stageEl || !hud || !calib || !wrap) return;

    const vw = videoMetaDim.width || matchData?.video?.width || videoRef.current?.videoWidth || 1280;
    const vh = videoMetaDim.height || matchData?.video?.height || videoRef.current?.videoHeight || 720;

    if (window.innerWidth < 768) {
      const mobileW = Math.min(390, Math.max(300, wrap.clientWidth || 390));
      const aspect = vh / Math.max(1, vw);
      const mobileH = Math.min(540, Math.max(320, Math.round(mobileW * Math.min(1.6, Math.max(0.56, aspect)))));
      stageEl.style.width = `${mobileW}px`;
      stageEl.style.height = `${mobileH}px`;
      hud.width = mobileW;
      hud.height = mobileH;
      calib.width = mobileW;
      calib.height = mobileH;
      return;
    }

    const maxW = Math.max(420, wrap.clientWidth - 8);
    const maxH = 500;
    const scale = Math.min(maxW / vw, maxH / vh);
    const dispW = Math.round(vw * scale);
    const dispH = Math.round(vh * scale);
    stageEl.style.width = `${dispW}px`;
    stageEl.style.height = `${dispH}px`;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    hud.width = Math.round(dispW * dpr);
    hud.height = Math.round(dispH * dpr);
    calib.width = Math.round(dispW * dpr);
    calib.height = Math.round(dispH * dpr);
  }, [videoRef, videoMetaDim, matchData]);

  const drawHudAtFrame = useCallback(
    (fIdx: number) => {
      const fps = matchData?.video?.fps || videoFps || 30;
      const vidIdx = Math.max(0, fIdx);
      window.__currentFrameIdx = vidIdx;
      if (!isScrubbingRef.current) setFrameIdxState(vidIdx);
      onCurrentFrameChange?.(vidIdx);
      if (!matchData || !matchData.frames?.length) {
        setDebugText(`frame_idx: ${vidIdx} (${(vidIdx / fps).toFixed(2)}s)`);
        const hud = hudCanvasRef.current;
        if (hud) hud.getContext("2d")?.clearRect(0, 0, hud.width, hud.height);
        return;
      }
      const hud = hudCanvasRef.current;
      if (!hud) return;
      const ctx = hud.getContext("2d");
      if (!ctx) return;

      const startFrame = matchData.video?.start_frame || 0;
      const total = matchData.frames.length;
      const vidFrames =
        videoRef.current?.duration && Number.isFinite(videoRef.current.duration)
          ? Math.round(videoRef.current.duration * fps)
          : startFrame + total;
      const maxIdx = Math.max(startFrame + total - 1, vidFrames - 1);
      setMaxSliderIdx(maxIdx);

      const analysisIdx = vidIdx - startFrame;
      if (analysisIdx < 0 || analysisIdx >= total) {
        setDebugText(`frame_idx: ${vidIdx} (${(vidIdx / fps).toFixed(2)}s)`);
        renderOutOfRangeHud(ctx, matchData, vidIdx, layers, scoreState, hud.width, hud.height);
        return;
      }

      const fr = matchData.frames[analysisIdx];
      setDebugText(`frame_idx: ${vidIdx} (${fr.t.toFixed(2)}s)`);

      onSyncScoreAtFrame(analysisIdx);
      const stats = renderHudFrame(ctx, matchData, analysisIdx, layers, scoreState, hud.width, hud.height);
      window.__lastHudRenderStats = stats;
    },
    [matchData, videoRef, layers, scoreState, onSyncScoreAtFrame, onCurrentFrameChange]
  );

  const drawCalib = useCallback(() => {
    const calib = calibCanvasRef.current;
    if (!calib) return;
    const ctx = calib.getContext("2d");
    if (!ctx) return;
    const { vw, vh } = getVideoCoordSpace();
    const sx = calib.width / vw;
    const sy = calib.height / vh;
    const u = Math.max(0.8, Math.min(calib.width / 410, calib.height / 760));
    ctx.clearRect(0, 0, calib.width, calib.height);

    const wM = mode === "doubles" ? 6.1 : 5.18;
    if (calibPoints.length >= 6) {
      const { H, reprojErrorM } = solveCourtCalibration(calibPoints);
      const lines: Array<[[number, number], [number, number]]> = [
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

      ctx.save();
      const corners = [
        [0, 0],
        [wM, 0],
        [wM, 13.4],
        [0, 13.4],
      ].map(([xm, ym]) => courtToPx(H, xm, ym));
      ctx.beginPath();
      corners.forEach(([px, py], i) => {
        if (i === 0) ctx.moveTo(px * sx, py * sy);
        else ctx.lineTo(px * sx, py * sy);
      });
      ctx.closePath();
      ctx.fillStyle = reprojErrorM <= 0.25 ? "rgba(16, 185, 129, 0.14)" : "rgba(239, 68, 68, 0.18)";
      ctx.fill();

      for (const [[x1, y1], [x2, y2]] of lines) {
        const [px1, py1] = courtToPx(H, x1, y1);
        const [px2, py2] = courtToPx(H, x2, y2);
        ctx.beginPath();
        ctx.moveTo(px1 * sx, py1 * sy);
        ctx.lineTo(px2 * sx, py2 * sy);
        const isNet = y1 === 6.7 && y2 === 6.7;
        ctx.strokeStyle = reprojErrorM > 0.25 ? "#EF4444" : isNet ? "#FACC15" : "#10B981";
        ctx.lineWidth = (isNet ? 2.4 : 1.7) * u;
        ctx.stroke();
      }
      ctx.restore();
    }

    const ptNames = ["P1 Xa-T", "P2 Xa-P", "P3 Lưới-T", "P4 Lưới-P", "P5 Gần-T", "P6 Gần-P"];
    calibPoints.forEach((p, idx) => {
      const cx = p.px[0] * sx;
      const cy = p.px[1] * sy;
      ctx.beginPath();
      ctx.arc(cx, cy, 6.5 * u, 0, Math.PI * 2);
      ctx.fillStyle = "#10B981";
      ctx.fill();
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 2 * u;
      ctx.stroke();

      ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
      ctx.fillRect(cx + 9 * u, cy - 10 * u, 60 * u, 17 * u);
      ctx.fillStyle = "#FFFFFF";
      ctx.font = `600 ${Math.round(9 * u)}px "Be Vietnam Pro", sans-serif`;
      ctx.fillText(ptNames[idx] || `P${idx + 1}`, cx + 12 * u, cy + 2 * u);
    });

    assignedPlayers.forEach((ap, idx) => {
      const cx = ap.px[0] * sx;
      const cy = ap.px[1] * sy;
      ctx.beginPath();
      ctx.arc(cx, cy, 7.5 * u, 0, Math.PI * 2);
      ctx.fillStyle = PLAYER_COLORS[idx % PLAYER_COLORS.length];
      ctx.fill();
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 2 * u;
      ctx.stroke();

      ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
      ctx.fillRect(cx - 34 * u, cy - 27 * u, 68 * u, 17 * u);
      ctx.fillStyle = "#FFFFFF";
      ctx.font = `600 ${Math.round(9 * u)}px "Be Vietnam Pro", sans-serif`;
      ctx.fillText(`${ap.name} (${ap.team})`, cx - 29 * u, cy - 15 * u);
    });
  }, [calibPoints, assignedPlayers, mode, getVideoCoordSpace]);

  useEffect(() => {
    fitStage();
    const onResize = () => {
      fitStage();
      if (isCalibMode) drawCalib();
      else drawHudAtFrame(window.__currentFrameIdx || 0);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [fitStage, isCalibMode, drawCalib, drawHudAtFrame]);

  useEffect(() => {
    const vid = videoRef.current;
    if (!vid || !matchData) return;
    if (matchData.match_id?.startsWith("mock_")) {
      vid.muted = true;
      setIsMuted(true);
    } else {
      vid.muted = false;
      vid.volume = 1.0;
      setIsMuted(false);
      setVolumePct(100);
    }
  }, [videoRef, matchData?.match_id]);

  useEffect(() => {
    if (isCalibMode) drawCalib();
    else drawHudAtFrame(window.__currentFrameIdx || 0);
  }, [isCalibMode, drawCalib, drawHudAtFrame, matchData, layers, scoreState]);

  // Frame-accurate sync loop
  useEffect(() => {
    const vid = videoRef.current;
    if (!vid) return;
    let cancelled = false;
    let rafId = 0;

    const syncFromTime = (t: number) => {
      const fps = matchData?.video?.fps || videoFps || 30;
      const fIdx = Math.round(t * fps);
      window.__currentFrameIdx = fIdx;
      if (!matchData?.video || isCalibMode) {
        if (!isScrubbingRef.current) setFrameIdxState(fIdx);
        setDebugText(`frame_idx: ${fIdx} (${t.toFixed(2)}s)`);
        return;
      }
      drawHudAtFrame(fIdx);
    };

    const startLoop = () => {
      if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
        const onFrame = (_now: number, meta: { mediaTime: number }) => {
          if (cancelled) return;
          syncFromTime(meta.mediaTime);
          (vid as any).requestVideoFrameCallback(onFrame);
        };
        (vid as any).requestVideoFrameCallback(onFrame);
      } else {
        const tick = () => {
          if (cancelled) return;
          syncFromTime(vid.currentTime);
          rafId = requestAnimationFrame(tick);
        };
        rafId = requestAnimationFrame(tick);
      }
    };

    const onSeeked = () => {
      const fps = matchData?.video?.fps || videoFps || 30;
      const fIdx = Math.round(vid.currentTime * fps);
      window.__currentFrameIdx = fIdx;
      if (!isScrubbingRef.current) setFrameIdxState(fIdx);
      setDebugText(`frame_idx: ${fIdx} (${vid.currentTime.toFixed(2)}s)`);
      syncFromTime(vid.currentTime);
    };
    const onLoadedMeta = () => {
      const fps = matchData?.video?.fps || videoFps || 30;
      if (vid.duration && Number.isFinite(vid.duration)) {
        setMaxSliderIdx(Math.max(1, Math.round(vid.duration * fps) - 1));
      }
      if (pendingSeekRef.current !== null) {
        const target = pendingSeekRef.current;
        pendingSeekRef.current = null;
        vid.currentTime = target;
        const fIdx = Math.round(target * fps);
        window.__currentFrameIdx = fIdx;
        setFrameIdxState(fIdx);
        setDebugText(`frame_idx: ${fIdx} (${target.toFixed(2)}s)`);
        onPendingSeekApplied?.();
      }
      fitStage();
      if (isCalibMode) drawCalib();
      else drawHudAtFrame(window.__currentFrameIdx || 0);
    };
    const onPlay = () => setIsPlaying(true);
    const onPause = () => setIsPlaying(false);

    vid.addEventListener("seeked", onSeeked);
    vid.addEventListener("loadedmetadata", onLoadedMeta);
    vid.addEventListener("play", onPlay);
    vid.addEventListener("pause", onPause);
    startLoop();

    return () => {
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
      vid.removeEventListener("seeked", onSeeked);
      vid.removeEventListener("loadedmetadata", onLoadedMeta);
      vid.removeEventListener("play", onPlay);
      vid.removeEventListener("pause", onPause);
    };
  }, [videoRef, matchData, isCalibMode, drawHudAtFrame, drawCalib, fitStage, onPendingSeekApplied]);

  // Expose deterministic test hooks
  useEffect(() => {
    window.__seekToTime = async (targetSec: number) => {
      const vid = videoRef.current;
      if (!vid || !matchData) throw new Error("Match data not loaded");
      if (vid.readyState < 1) {
        await new Promise<void>((res) => {
          const done = () => {
            vid.removeEventListener("loadedmetadata", done);
            vid.removeEventListener("error", done);
            res();
          };
          vid.addEventListener("loadedmetadata", done);
          vid.addEventListener("error", done);
          setTimeout(done, 1200);
        });
      }
      await new Promise<void>((resolve) => {
        let settled = false;
        const finish = () => {
          if (settled) return;
          settled = true;
          vid.removeEventListener("seeked", finish);
          const fIdx = Math.round(targetSec * (matchData.video?.fps || 30));
          drawHudAtFrame(fIdx);
          resolve();
        };
        vid.addEventListener("seeked", finish);
        vid.currentTime = targetSec;
        setTimeout(finish, 800);
      });
    };

    window.__toggleMute = (forceMute?: boolean) => {
      const vid = videoRef.current;
      if (!vid) return false;
      vid.muted = typeof forceMute === "boolean" ? forceMute : !vid.muted;
      if (!vid.muted && vid.volume === 0) {
        vid.volume = 0.8;
        setVolumePct(80);
      }
      setIsMuted(vid.muted || vid.volume === 0);
      return !vid.muted;
    };
  }, [videoRef, matchData, drawHudAtFrame]);

  const togglePlayPause = () => {
    const vid = videoRef.current;
    if (!vid) return;
    if (vid.paused) {
      vid.muted = false;
      setIsMuted(false);
      vid.play().catch(() => {
        vid.muted = true;
        setIsMuted(true);
        vid.play().catch(() => {});
      });
    } else {
      vid.pause();
    }
  };

  const seekRelative = (deltaSec: number) => {
    const vid = videoRef.current;
    if (!vid) return;
    const fps = matchData?.video?.fps || 30;
    const maxDur = vid.duration && Number.isFinite(vid.duration) ? vid.duration : matchData?.video?.duration_sec || 15;
    const nextSec = Math.max(0, Math.min(maxDur, (vid.currentTime || 0) + deltaSec));
    vid.currentTime = nextSec;
    drawHudAtFrame(Math.round(nextSec * fps));
  };

  const eventToVideoPx = (e: React.PointerEvent<HTMLCanvasElement>): [number, number] => {
    const c = calibCanvasRef.current!;
    const rect = c.getBoundingClientRect();
    const { vw, vh } = getVideoCoordSpace();
    return [((e.clientX - rect.left) / rect.width) * vw, ((e.clientY - rect.top) / rect.height) * vh];
  };

  const handleCalibPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const [px, py] = eventToVideoPx(e);
    const { vw, vh } = getVideoCoordSpace();
    const hitRadius = Math.max(vw, vh) * 0.032;

    for (let i = 0; i < calibPoints.length; i++) {
      if (Math.hypot(px - calibPoints[i].px[0], py - calibPoints[i].px[1]) <= hitRadius) {
        draggingHandleRef.current = { type: "calib", idx: i };
        e.currentTarget.setPointerCapture(e.pointerId);
        return;
      }
    }
    for (let i = 0; i < assignedPlayers.length; i++) {
      if (Math.hypot(px - assignedPlayers[i].px[0], py - assignedPlayers[i].px[1]) <= hitRadius) {
        draggingHandleRef.current = { type: "player", idx: i };
        e.currentTarget.setPointerCapture(e.pointerId);
        return;
      }
    }
    if (calibPoints.length < 6) {
      window.__addCalibPointPx?.(px, py);
    } else if (assignedPlayers.length < 4) {
      const idx = assignedPlayers.length + 1;
      const team: "A" | "B" = py > vh * 0.54 ? "A" : "B";
      const defaults = ["P1 (Gần)", "P2 (Gần)", "P3 (Xa)", "P4 (Xa)"];
      window.__assignPlayerTap?.(px, py, defaults[idx - 1] || `VĐV ${idx}`, team);
    }
  };

  const handleCalibPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const handle = draggingHandleRef.current;
    if (!handle) return;
    const [px, py] = eventToVideoPx(e);
    if (handle.type === "calib") {
      const next = calibPoints.map((pt, i) => (i === handle.idx ? { ...pt, px: [px, py] as [number, number] } : pt));
      if (next.length === 6 && [0, 1, 4, 5].includes(handle.idx)) {
        const { H } = solveCourtCalibration(next);
        const w = mode === "doubles" ? 6.1 : 5.18;
        next[2] = { ...next[2], px: courtToPx(H, 0.0, 6.7) };
        next[3] = { ...next[3], px: courtToPx(H, w, 6.7) };
      }
      const { reprojErrorM } = next.length >= 6 ? solveCourtCalibration(next) : { reprojErrorM: 999 };
      onSetCalibPoints(next, next.length >= 6, reprojErrorM);
    } else {
      const nextP = assignedPlayers.map((p, i) => (i === handle.idx ? { ...p, px: [px, py] as [number, number] } : p));
      onSetAssignedPlayers(nextP);
    }
  };

  return (
    <div className="flex flex-col gap-2.5">
      <div
        id="stage-wrap"
        ref={stageWrapRef}
        onDragOver={(e) => {
          e.preventDefault();
          setDragHover(true);
        }}
        onDragLeave={() => setDragHover(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragHover(false);
          const f = e.dataTransfer?.files?.[0];
          if (f) onDropFile(f);
        }}
        className={`w-full bg-slate-900 rounded-2xl border ${
          dragHover ? "border-emerald-400 ring-2 ring-emerald-300" : "border-slate-200"
        } flex items-center justify-center p-1 sm:p-2 relative overflow-hidden`}
      >
        <div
          id="stage"
          ref={stageRef}
          style={{ width: "390px", height: "420px" }}
          className="relative bg-slate-950 rounded-xl overflow-hidden shadow-md"
        >
          <video
            id="match-video"
            ref={videoRef}
            src={videoSrc || undefined}
            playsInline
            preload="auto"
            className="absolute inset-0 w-full h-full object-fill bg-slate-950"
          />
          <canvas
            id="hud-canvas"
            ref={hudCanvasRef}
            width={480}
            height={540}
            style={{ display: isCalibMode ? "none" : "block" }}
            className="absolute inset-0 w-full h-full pointer-events-none z-10"
          />
          <canvas
            id="calib-canvas"
            ref={calibCanvasRef}
            width={480}
            height={540}
            onPointerDown={handleCalibPointerDown}
            onPointerMove={handleCalibPointerMove}
            onPointerUp={() => {
              draggingHandleRef.current = null;
            }}
            style={{ display: isCalibMode ? "block" : "none" }}
            className="absolute inset-0 w-full h-full z-20 cursor-crosshair touch-none"
          />

          <input
            id="video-file-input"
            type="file"
            accept="video/mp4,video/quicktime,video/webm"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onDropFile(f);
              e.target.value = "";
            }}
          />

          <div
            id="empty-stage-overlay"
            style={{ display: isEmpty || isUploading ? "flex" : "none" }}
            className="absolute inset-0 z-30 bg-gradient-to-br from-emerald-50 via-white to-sky-50 flex-col items-center justify-center gap-3 p-6 text-center"
          >
            <div className="w-12 h-12 rounded-2xl bg-emerald-100 text-emerald-700 flex items-center justify-center border border-emerald-200">
              {isUploading ? <Loader2 className="w-6 h-6 animate-spin" /> : <Upload className="w-6 h-6" />}
            </div>

            {isUploading ? (
              <div className="w-full max-w-xs flex flex-col items-center gap-2.5">
                <h2 className="text-base font-bold text-slate-900">Đang tải lên và nhận diện sân</h2>
                <div
                  id="upload-progress-track"
                  className="h-2.5 w-full bg-slate-200 rounded-full overflow-hidden"
                >
                  <div
                    id="upload-progress-fill"
                    className="h-full bg-emerald-600 transition-all duration-200"
                    style={{ width: `${uploadProgressPct ?? 12}%` }}
                  />
                </div>
                <p className="text-xs font-medium text-emerald-700">
                  {uploadProgressPct ?? 0}% · {uploadStatusText}
                </p>
              </div>
            ) : (
              <>
                <h2 className="text-base font-bold text-slate-900">Tải video trận đấu hoặc buổi tập</h2>
                <p className="text-xs text-slate-600 max-w-sm leading-relaxed">
                  Chọn hoặc kéo thả file MP4/MOV. Hệ thống tự động tìm khung hình rõ sân và vị trí người chơi.
                </p>
                <label
                  htmlFor="video-file-input"
                  className="inline-flex items-center gap-2 px-4 py-2.5 text-xs font-semibold bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl cursor-pointer shadow-xs"
                >
                  <Upload className="w-4 h-4" /> Chọn video từ máy
                </label>
              </>
            )}
          </div>

          <div
            id="calib-banner"
            style={{ display: isCalibMode ? "block" : "none" }}
            className="absolute top-3 left-1/2 -translate-x-1/2 bg-slate-900/90 text-white border border-emerald-400 px-3 py-1 rounded-lg text-[11px] font-medium z-20 whitespace-nowrap pointer-events-none"
          >
            Kéo 6 điểm (P1–P6) khớp 4 góc sân &amp; 2 cọc lưới
          </div>
        </div>
      </div>

      {/* Bright Control Bar */}
      <div className="bg-white border border-slate-200 rounded-xl p-2.5 flex flex-col gap-2 shadow-2xs">
        <div className="flex items-center gap-1.5 flex-wrap sm:flex-nowrap">
          <button
            id="btn-play-pause"
            type="button"
            onClick={togglePlayPause}
            aria-label="Phát hoặc tạm dừng"
            className="inline-flex items-center justify-center p-2 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white"
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
          </button>
          <button
            type="button"
            onClick={() => seekRelative(-3)}
            className="hidden sm:inline-flex items-center gap-1 px-2 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 rounded-lg text-slate-700"
          >
            <RotateCcw className="w-3.5 h-3.5" /> 3s
          </button>
          <input
            id="timeline-slider"
            type="range"
            min={0}
            max={maxSliderIdx}
            step={1}
            value={Math.min(maxSliderIdx, frameIdxState)}
            onPointerDown={() => {
              isScrubbingRef.current = true;
            }}
            onPointerUp={() => {
              isScrubbingRef.current = false;
            }}
            onInput={(e) => {
              isScrubbingRef.current = true;
              const f = Number((e.target as HTMLInputElement).value);
              const fps = matchData?.video?.fps || videoFps || 30;
              if (videoRef.current) {
                videoRef.current.pause();
                videoRef.current.currentTime = f / fps;
              }
              setFrameIdxState(f);
              drawHudAtFrame(f);
            }}
            onChange={(e) => {
              isScrubbingRef.current = false;
              const f = Number(e.target.value);
              const fps = matchData?.video?.fps || videoFps || 30;
              if (videoRef.current) videoRef.current.currentTime = f / fps;
              setFrameIdxState(f);
              drawHudAtFrame(f);
            }}
            className="flex-1 min-w-[80px] accent-emerald-600 cursor-pointer"
          />
          <button
            type="button"
            onClick={() => seekRelative(3)}
            className="hidden sm:inline-flex items-center gap-1 px-2 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 rounded-lg text-slate-700"
          >
            3s <RotateCw className="w-3.5 h-3.5" />
          </button>
          <button
            id="btn-mute"
            type="button"
            onClick={() => window.__toggleMute?.()}
            aria-label="Bật tắt âm thanh"
            className="p-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700"
          >
            {isMuted ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
          </button>
          <input
            id="volume-slider"
            type="range"
            min={0}
            max={100}
            value={volumePct}
            onChange={(e) => {
              const v = Number(e.target.value);
              setVolumePct(v);
              if (videoRef.current) {
                videoRef.current.volume = v / 100;
                videoRef.current.muted = v === 0;
              }
              setIsMuted(v === 0);
            }}
            className="hidden sm:block w-14 accent-slate-700"
          />
          <button
            id="btn-speed"
            type="button"
            onClick={() => {
              const next = (speedIdx + 1) % SPEEDS.length;
              setSpeedIdx(next);
              setSpeedLabel(`${SPEEDS[next]}x`);
              if (videoRef.current) videoRef.current.playbackRate = SPEEDS[next];
            }}
            className="inline-flex items-center gap-1 px-2 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 rounded-lg text-slate-700"
          >
            <Gauge className="w-3.5 h-3.5" /> {speedLabel}
          </button>
          <button
            id="btn-replay"
            type="button"
            onClick={() => {
              const vid = videoRef.current;
              if (!vid || !matchData) return;
              vid.currentTime = Math.max(0, (vid.currentTime || 0) - 2.5);
              vid.playbackRate = 0.35;
              setSpeedLabel("0.35x");
              vid.play().catch(() => {});
            }}
            className="inline-flex items-center gap-1 px-2 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 rounded-lg text-slate-700"
            title="Quay chậm 0.35x"
          >
            <Rewind className="w-3.5 h-3.5" />
          </button>
          <span id="debug-frame" className="font-num text-xs text-slate-500 min-w-[100px] text-right">
            {debugText}
          </span>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-100 text-xs">
          {/* Score Capsule */}
          <div className="inline-flex items-center gap-1 bg-slate-50 border border-slate-200 rounded-lg px-2 py-1">
            <button
              id="btn-score-a"
              type="button"
              onClick={() =>
                onAddPoint("A", window.__currentFrameIdx || 0, videoRef.current?.currentTime || 0)
              }
              className="px-2 py-0.5 text-[11px] font-semibold bg-blue-50 text-blue-700 border border-blue-200 rounded hover:bg-blue-100"
            >
              +A
            </button>
            <span id="score-display" className="font-num text-base font-bold text-slate-900 px-2">
              {scoreState.teamA} - {scoreState.teamB}
            </span>
            <button
              id="btn-score-b"
              type="button"
              onClick={() =>
                onAddPoint("B", window.__currentFrameIdx || 0, videoRef.current?.currentTime || 0)
              }
              className="px-2 py-0.5 text-[11px] font-semibold bg-pink-50 text-pink-700 border border-pink-200 rounded hover:bg-pink-100"
            >
              +B
            </button>
            <button
              id="btn-score-undo"
              type="button"
              onClick={onUndoPoint}
              aria-label="Hoàn tác điểm"
              className="p-1 text-slate-600 hover:text-slate-900"
            >
              <Undo2 className="w-3.5 h-3.5" />
            </button>
            <button
              id="btn-score-reset"
              type="button"
              onClick={onResetScore}
              aria-label="Đặt lại điểm"
              className="p-1 text-slate-600 hover:text-slate-900"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Layer toggles */}
          <div id="layer-toggles" className="flex flex-wrap items-center gap-3 text-[11px] text-slate-600">
            {(
              [
                ["topBar", "Tỉ số"],
                ["footRings", "Vòng chân"],
                ["playerTags", "Thẻ tên"],
                ["lockOn", "Đường cầu"],
                ["moveTable", "Tốc độ"],
                ["courtMap", "Sân 2D"],
              ] as const
            ).map(([key, label]) => (
              <label key={key} className="inline-flex items-center gap-1 cursor-pointer select-none">
                <input
                  type="checkbox"
                  data-layer={key}
                  checked={layers[key]}
                  onChange={(e) => setLayers((prev) => ({ ...prev, [key]: e.target.checked }))}
                  className="accent-emerald-600"
                />
                {label}
              </label>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
