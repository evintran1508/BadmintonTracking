import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Maximize,
  Minimize,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  Rewind,
  Settings,
  Upload,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { CalibPoint, MatchDocument } from "../types/match";
import { MAX_UPLOAD_MB, MAX_VIDEO_DURATION_MIN } from "../../workflow.mjs";
import { PLAYER_DISTINCT_COLORS } from "../lib/matchAnalytics";
import { renderHudFrame, renderOutOfRangeHud, type HudLayerState } from "../lib/hudRenderer";
import { courtToPx, solveCourtCalibration } from "../lib/projection";
import type { ScoreState } from "../lib/scoreManager";
import type { AssignedPlayerDraft } from "./SetupPanel";

const PLAYER_COLORS = PLAYER_DISTINCT_COLORS;
const SPEEDS = [1.0, 0.5, 0.25];
const YT_SPEED_OPTIONS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5];

function formatClock(sec: number): string {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

export function VideoHudStage({
  videoRef,
  matchData,
  isEmpty,
  isUploading,
  videoSrc,
  videoMetaDim,
  videoFps = 30,
  pendingSeekSec,
  onPendingSeekApplied,
  isCalibMode,
  calibPoints,
  assignedPlayers,
  playerAnchorFrame,
  onSeekToPlayerAnchor,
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
  onVideoDurationChange,
}: {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  matchData: MatchDocument | null;
  isEmpty: boolean;
  isUploading: boolean;
  videoSrc: string;
  videoMetaDim: { width: number; height: number };
  videoFps?: number;
  pendingSeekSec: number | null;
  onPendingSeekApplied?: () => void;
  isCalibMode: boolean;
  calibPoints: CalibPoint[];
  assignedPlayers: AssignedPlayerDraft[];
  playerAnchorFrame: number | null;
  onSeekToPlayerAnchor: () => void;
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
  onVideoDurationChange?: (durationSec: number) => void;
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
    poseSkeleton: false,
    moveTable: true,
    courtMap: true,
  });
  const [hudPreset, setHudPreset] = useState<"ar" | "minimal" | "detail">("ar");
  const userToggledSkeletonRef = useRef<boolean>(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [volumePct, setVolumePct] = useState(100);
  const [speedIdx, setSpeedIdx] = useState(0);
  const [speedLabel, setSpeedLabel] = useState("1.0x");
  const [frameIdxState, setFrameIdxState] = useState(0);
  const showPlayerAnchors = playerAnchorFrame === null || frameIdxState === playerAnchorFrame;
  const [maxSliderIdx, setMaxSliderIdx] = useState(449);
  const [debugText, setDebugText] = useState("frame_idx: 0 (0.00s)");
  const [dragHover, setDragHover] = useState(false);
  const [ytSettingsOpen, setYtSettingsOpen] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [stageHovered, setStageHovered] = useState(false);

  const isScrubbingRef = useRef(false);
  const draggingHandleRef = useRef<{
    type: "calib" | "player";
    idx: number;
    startPointerPx: [number, number];
    startItemPx: [number, number];
  } | null>(null);
  const pendingSeekRef = useRef<number | null>(null);
  const loadedSrcRef = useRef<string>("");

  // Track unused legacy score callbacks cleanly without breaking parent prop interface
  void onAddPoint;
  void onUndoPoint;
  void onResetScore;

  useEffect(() => {
    pendingSeekRef.current = pendingSeekSec;
    const vid = videoRef.current;
    if (
      vid &&
      pendingSeekSec !== null &&
      vid.readyState >= 1 &&
      loadedSrcRef.current === videoSrc &&
      videoSrc !== ""
    ) {
      const fps = matchData?.video?.fps || videoFps || 30;
      vid.currentTime = pendingSeekSec;
      const fIdx = Math.round(pendingSeekSec * fps);
      window.__currentFrameIdx = fIdx;
      setFrameIdxState(fIdx);
      setDebugText(`frame_idx: ${fIdx} (${pendingSeekSec.toFixed(2)}s)`);
      pendingSeekRef.current = null;
      onPendingSeekApplied?.();
    }
  }, [pendingSeekSec, videoSrc, videoRef, matchData?.video?.fps, videoFps, onPendingSeekApplied]);

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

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
      const stats = renderHudFrame(
        ctx,
        matchData,
        analysisIdx,
        layers,
        scoreState,
        hud.width,
        hud.height,
        false,
        performance.now() * 0.001,
        analysisIdx
      );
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

    if (!showPlayerAnchors) return;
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
  }, [assignedPlayers, getVideoCoordSpace, showPlayerAnchors]);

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
    if (isCalibMode) {
      drawCalib();
      return;
    }
    const sf = matchData?.video?.start_frame || 0;
    const cur = window.__currentFrameIdx || 0;
    drawHudAtFrame(cur < sf ? sf : cur);

    if (!matchData?.frames?.length || isEmpty) return;
    let neonRafId = 0;
    let cancelled = false;
    const animateNeon = () => {
      if (cancelled) return;
      const hud = hudCanvasRef.current;
      const vid = videoRef.current;
      const ctx = hud?.getContext("2d");
      if (hud && ctx && matchData?.frames?.length) {
        const startF = matchData.video?.start_frame || 0;
        const fps = matchData.video?.fps || 30;
        const continuousFrame =
          vid && !vid.paused && Number.isFinite(vid.currentTime)
            ? vid.currentTime * fps - startF
            : Math.max(0, window.__currentFrameIdx || 0) - startF;
        if (continuousFrame >= 0 && continuousFrame < matchData.frames.length) {
          const analysisIdx = Math.max(0, Math.min(matchData.frames.length - 1, Math.round(continuousFrame)));
          window.__lastHudRenderStats = renderHudFrame(
            ctx,
            matchData,
            analysisIdx,
            layers,
            scoreState,
            hud.width,
            hud.height,
            false,
            performance.now() * 0.001,
            continuousFrame
          );
        }
      }
      neonRafId = requestAnimationFrame(animateNeon);
    };
    neonRafId = requestAnimationFrame(animateNeon);
    return () => {
      cancelled = true;
      cancelAnimationFrame(neonRafId);
    };
  }, [isCalibMode, isEmpty, drawCalib, drawHudAtFrame, matchData, layers, scoreState]);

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
      loadedSrcRef.current = videoSrc;
      const fps = matchData?.video?.fps || videoFps || 30;
      if (vid.duration && Number.isFinite(vid.duration) && vid.duration > 0) {
        setMaxSliderIdx(Math.max(1, Math.round(vid.duration * fps) - 1));
        onVideoDurationChange?.(vid.duration);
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
  }, [videoRef, videoSrc, matchData, videoFps, isCalibMode, drawHudAtFrame, drawCalib, fitStage, onPendingSeekApplied, onVideoDurationChange]);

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
    if (videoRef.current?.seeking) return;
    const [px, py] = eventToVideoPx(e);
    const { vw, vh } = getVideoCoordSpace();
    const hitRadius = Math.max(vw, vh) * 0.04;

    videoRef.current?.pause();
    if (!showPlayerAnchors && assignedPlayers.length > 0) {
      onSeekToPlayerAnchor();
      return;
    }
    for (let i = 0; i < assignedPlayers.length; i++) {
      if (Math.hypot(px - assignedPlayers[i].px[0], py - assignedPlayers[i].px[1]) <= hitRadius) {
        draggingHandleRef.current = {
          type: "player",
          idx: i,
          startPointerPx: [px, py],
          startItemPx: [assignedPlayers[i].px[0], assignedPlayers[i].px[1]],
        };
        e.currentTarget.setPointerCapture(e.pointerId);
        return;
      }
    }
    if (assignedPlayers.length < (mode === "doubles" ? 4 : 2)) {
      const idx = assignedPlayers.length + 1;
      const team: "A" | "B" = py > vh * 0.54 ? "A" : "B";
      const defaults = mode === "doubles" ? ["A1", "A2", "B1", "B2"] : ["A1", "B1"];
      window.__assignPlayerTap?.(px, py, defaults[idx - 1] || `A${idx}`, team);
    }
  };

  const handleCalibPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const handle = draggingHandleRef.current;
    if (!handle || !showPlayerAnchors) return;
    const [px, py] = eventToVideoPx(e);
    const nextPx: [number, number] = [
      handle.startItemPx[0] + (px - handle.startPointerPx[0]),
      handle.startItemPx[1] + (py - handle.startPointerPx[1]),
    ];
    const nextP = assignedPlayers.map((p, i) => (i === handle.idx ? { ...p, px: nextPx } : p));
    onSetAssignedPlayers(nextP);
  };

  const fpsNow = matchData?.video?.fps || videoFps || 30;
  const currentSec = frameIdxState / fpsNow;
  const totalSec =
    videoRef.current?.duration && Number.isFinite(videoRef.current.duration)
      ? videoRef.current.duration
      : maxSliderIdx / fpsNow;
  const progressPct = Math.max(0, Math.min(100, (Math.min(maxSliderIdx, frameIdxState) / Math.max(1, maxSliderIdx)) * 100));
  const controlsVisible = !isEmpty && !isUploading && (!isPlaying || stageHovered || ytSettingsOpen || isCalibMode);

  const toggleFullscreen = async () => {
    const target = stageWrapRef.current;
    if (!target) return;
    try {
      if (!document.fullscreenElement) {
        await target.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {}
  };

  return (
    <div className="flex flex-col gap-2">
      <div
        id="stage-wrap"
        ref={stageWrapRef}
        onMouseEnter={() => setStageHovered(true)}
        onMouseLeave={() => setStageHovered(false)}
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
        className={`w-full rounded-2xl border ${
          isEmpty || isUploading
            ? "bg-white border-2 border-dashed min-h-[290px] sm:min-h-[320px] p-4 sm:p-6 shadow-2xs " +
              (dragHover ? "border-red-500 ring-2 ring-red-200 bg-red-50/30" : "border-slate-300")
            : "bg-slate-950 p-0 shadow-sm " +
              (dragHover ? "border-red-500 ring-2 ring-red-300" : "border-slate-200")
        } flex items-center justify-center relative overflow-hidden`}
      >
        <div
          id="stage"
          ref={stageRef}
          style={{ width: "390px", height: "420px" }}
          className="relative bg-black rounded-xl overflow-hidden shadow-md group"
        >
          <video
            id="match-video"
            ref={videoRef}
            src={videoSrc || undefined}
            playsInline
            preload="auto"
            onClick={() => {
              if (!isCalibMode && !isEmpty && !isUploading) {
                setYtSettingsOpen(false);
                togglePlayPause();
              }
            }}
            className="absolute inset-0 w-full h-full object-fill bg-black cursor-pointer"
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
        </div>

        <div
          id="empty-stage-overlay"
          style={{ display: isEmpty ? "flex" : "none" }}
          className="absolute inset-0 z-50 bg-white flex-col items-center justify-center gap-3 p-5 sm:p-8 text-center"
        >
          <div className="w-12 h-12 rounded-full bg-slate-100 text-slate-600 flex items-center justify-center border border-slate-200">
            <Upload className="w-5 h-5" />
          </div>

          <div className="text-sm sm:text-base font-bold text-slate-900">
            Kéo thả video vào đây hoặc{" "}
            <label
              htmlFor="video-file-input"
              className="text-red-600 hover:text-red-700 underline decoration-red-400 cursor-pointer"
            >
              chọn từ thiết bị
            </label>
          </div>
          <p className="text-xs text-slate-500 max-w-md leading-relaxed">
            Hỗ trợ MP4, MOV hoặc WebM · Tối đa {MAX_VIDEO_DURATION_MIN} phút và {MAX_UPLOAD_MB} MB
          </p>
          <div className="flex flex-wrap items-center justify-center gap-2 pt-0.5">
            {["Góc quay sau sân", "Hình ảnh rõ nét", "Tự phân biệt Đơn hoặc Đôi"].map((tag) => (
              <span
                key={tag}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-slate-50 border border-slate-200 text-[11px] font-medium text-slate-600"
              >
                <span className="text-emerald-600 font-bold">✓</span> {tag}
              </span>
            ))}
          </div>
          <label
            htmlFor="video-file-input"
            className="mt-1 inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold bg-red-600 hover:bg-red-700 text-white rounded-xl cursor-pointer shadow-xs"
          >
            <Upload className="w-3.5 h-3.5" /> Tải video từ máy
          </label>
        </div>

        {/* YouTube-style Settings Popover (anchored above gear icon on #stage-wrap) */}
        <div
          id="yt-settings-popover"
          className={`absolute bottom-14 right-2.5 z-40 w-[276px] sm:w-80 max-w-[calc(100%-1.25rem)] max-h-[82%] overflow-y-auto rounded-xl bg-neutral-900/95 backdrop-blur-md border border-white/15 shadow-2xl p-3 text-white transition-all duration-150 ${
            ytSettingsOpen && !isEmpty && !isUploading
              ? "opacity-100 translate-y-0 pointer-events-auto"
              : "opacity-0 translate-y-2 pointer-events-none"
          }`}
        >
          <div className="flex flex-col gap-3 text-xs">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-neutral-400 mb-1.5">
                Tốc độ phát
              </div>
              <div className="grid grid-cols-6 gap-1">
                {YT_SPEED_OPTIONS.map((spd) => {
                  const active = speedLabel === `${spd}x`;
                  return (
                    <button
                      key={spd}
                      type="button"
                      onClick={() => {
                        const idxFound = SPEEDS.indexOf(spd);
                        if (idxFound >= 0) setSpeedIdx(idxFound);
                        setSpeedLabel(`${spd}x`);
                        if (videoRef.current) videoRef.current.playbackRate = spd;
                        if (!userToggledSkeletonRef.current) {
                          setLayers((prev) => ({ ...prev, poseSkeleton: spd < 0.75 || hudPreset === "detail" }));
                        }
                      }}
                      className={`py-1 rounded-md text-[11px] font-medium transition ${
                        active
                          ? "bg-red-600 text-white font-semibold"
                          : "bg-white/10 hover:bg-white/20 text-neutral-200"
                      }`}
                    >
                      {spd}x
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="border-t border-white/10 pt-2.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-neutral-400 mb-1.5">
                Chế độ hiển thị
              </div>
              <div className="grid grid-cols-3 gap-1">
                {(
                  [
                    ["ar", "Game AR"],
                    ["minimal", "Tối giản"],
                    ["detail", "Chi tiết"],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    data-preset={key}
                    onClick={() => {
                      setHudPreset(key);
                      if (key === "ar") {
                        userToggledSkeletonRef.current = false;
                        setLayers({
                          topBar: true,
                          footRings: true,
                          playerTags: true,
                          lockOn: true,
                          poseSkeleton: (videoRef.current?.playbackRate || 1) < 0.75,
                          moveTable: true,
                          courtMap: true,
                        });
                      } else if (key === "minimal") {
                        userToggledSkeletonRef.current = true;
                        setLayers({
                          topBar: false,
                          footRings: true,
                          playerTags: true,
                          lockOn: true,
                          poseSkeleton: false,
                          moveTable: false,
                          courtMap: false,
                        });
                      } else {
                        userToggledSkeletonRef.current = true;
                        setLayers({
                          topBar: true,
                          footRings: true,
                          playerTags: true,
                          lockOn: true,
                          poseSkeleton: true,
                          moveTable: true,
                          courtMap: true,
                        });
                      }
                    }}
                    className={`py-1 rounded-md text-[11px] font-medium transition ${
                      hudPreset === key
                        ? "bg-red-600 text-white font-semibold"
                        : "bg-white/10 hover:bg-white/20 text-neutral-200"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="border-t border-white/10 pt-2.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-neutral-400 mb-1.5">
                Lớp hiển thị trên video
              </div>
              <div id="layer-toggles" className="grid grid-cols-2 gap-1.5 text-[11px]">
                {(
                  [
                    ["topBar", "Thông số"],
                    ["footRings", "Vòng chân"],
                    ["playerTags", "Tên VĐV"],
                    ["lockOn", "Đường cầu"],
                    ["poseSkeleton", "Khung xương"],
                    ["moveTable", "Di chuyển"],
                    ["courtMap", "Sân 2D"],
                  ] as const
                ).map(([key, label]) => (
                  <label
                    key={key}
                    className="flex items-center justify-between gap-1.5 px-2 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 cursor-pointer select-none"
                  >
                    <span className="text-neutral-200 truncate">{label}</span>
                    <input
                      type="checkbox"
                      data-layer={key}
                      checked={layers[key]}
                      onChange={(e) => {
                        if (key === "poseSkeleton") userToggledSkeletonRef.current = true;
                        setLayers((prev) => ({ ...prev, [key]: e.target.checked }));
                      }}
                      className="accent-red-500 w-3.5 h-3.5 cursor-pointer"
                    />
                  </label>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* YouTube-style Overlaid Bottom Control Bar (spans full #stage-wrap width) */}
        <div
          id="yt-controls-bar"
          className={`absolute inset-x-0 bottom-0 z-30 bg-gradient-to-t from-black/95 via-black/65 to-transparent pt-7 pb-2 px-3 text-white transition-opacity duration-200 ${
            controlsVisible ? "opacity-100 pointer-events-auto" : "opacity-0 pointer-events-none"
          }`}
        >
          {/* Full-width Scrub Bar */}
          <div className="relative flex items-center w-full mb-1.5">
            <input
              id="timeline-slider"
              type="range"
              min={0}
              max={maxSliderIdx}
              step={1}
              value={Math.min(maxSliderIdx, frameIdxState)}
              style={{
                background: `linear-gradient(to right, #ef4444 0%, #ef4444 ${progressPct}%, rgba(255,255,255,0.3) ${progressPct}%, rgba(255,255,255,0.3) 100%)`,
              }}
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
              className="w-full h-1.5 rounded-full appearance-none cursor-pointer accent-red-600"
            />
          </div>

          {/* Bottom Button Row */}
          <div className="flex items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-1.5 sm:gap-2 min-w-0">
              <button
                id="btn-play-pause"
                type="button"
                onClick={togglePlayPause}
                aria-label="Phát hoặc tạm dừng"
                className="inline-flex items-center justify-center p-1.5 rounded-lg hover:bg-white/15 text-white transition"
              >
                {isPlaying ? <Pause className="w-4 h-4 fill-white" /> : <Play className="w-4 h-4 fill-white" />}
              </button>

              <button
                type="button"
                onClick={() => seekRelative(-3)}
                title="Tua lùi 3 giây"
                className="hidden sm:inline-flex items-center gap-0.5 px-1.5 py-1 rounded hover:bg-white/15 text-[11px] font-medium text-white/90"
              >
                <RotateCcw className="w-3.5 h-3.5" /> 3s
              </button>
              <button
                type="button"
                onClick={() => seekRelative(3)}
                title="Tua tới 3 giây"
                className="hidden sm:inline-flex items-center gap-0.5 px-1.5 py-1 rounded hover:bg-white/15 text-[11px] font-medium text-white/90"
              >
                3s <RotateCw className="w-3.5 h-3.5" />
              </button>

              <div className="flex items-center gap-1 group/vol">
                <button
                  id="btn-mute"
                  type="button"
                  onClick={() => window.__toggleMute?.()}
                  aria-label="Bật tắt âm thanh"
                  className="p-1.5 rounded-lg hover:bg-white/15 text-white transition"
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
                  className="hidden sm:block w-14 h-1 accent-white cursor-pointer"
                />
              </div>

              <div className="flex items-center gap-1.5 text-[11px] font-mono text-white/90 truncate">
                <span>
                  {formatClock(currentSec)} / {formatClock(totalSec)}
                </span>
              </div>
            </div>

            <div className="flex items-center gap-1 sm:gap-1.5 shrink-0">
              <button
                id="btn-replay"
                type="button"
                onClick={() => {
                  const vid = videoRef.current;
                  if (!vid || !matchData) return;
                  vid.currentTime = Math.max(0, (vid.currentTime || 0) - 2.5);
                  vid.playbackRate = 0.35;
                  setSpeedLabel("0.35x");
                  if (!userToggledSkeletonRef.current) {
                    setLayers((prev) => ({ ...prev, poseSkeleton: true }));
                  }
                  vid.play().catch(() => {});
                }}
                className="p-1.5 rounded-lg hover:bg-white/15 text-white/90 hover:text-white"
                title="Quay chậm 0.35x"
              >
                <Rewind className="w-4 h-4" />
              </button>

              <button
                id="btn-speed"
                type="button"
                onClick={() => {
                  const next = (speedIdx + 1) % SPEEDS.length;
                  const nextSpd = SPEEDS[next];
                  setSpeedIdx(next);
                  setSpeedLabel(`${nextSpd}x`);
                  if (videoRef.current) videoRef.current.playbackRate = nextSpd;
                  if (!userToggledSkeletonRef.current) {
                    setLayers((prev) => ({ ...prev, poseSkeleton: nextSpd < 0.75 || hudPreset === "detail" }));
                  }
                }}
                className="px-1.5 py-1 rounded hover:bg-white/15 text-[11px] font-semibold text-white/90 font-mono"
                title="Đổi tốc độ nhanh"
              >
                {speedLabel}
              </button>

              <button
                id="btn-yt-settings"
                type="button"
                onClick={() => setYtSettingsOpen((v) => !v)}
                aria-label="Cài đặt video"
                aria-expanded={ytSettingsOpen}
                title="Cài đặt phát & hiển thị"
                className={`p-1.5 rounded-lg hover:bg-white/15 text-white transition-transform duration-200 ${
                  ytSettingsOpen ? "bg-white/20 rotate-45" : ""
                }`}
              >
                <Settings className="w-4 h-4" />
              </button>

              <button
                id="btn-fullscreen"
                type="button"
                onClick={toggleFullscreen}
                aria-label="Toàn màn hình"
                title="Toàn màn hình"
                className="p-1.5 rounded-lg hover:bg-white/15 text-white"
              >
                {isFullscreen ? <Minimize className="w-4 h-4" /> : <Maximize className="w-4 h-4" />}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
