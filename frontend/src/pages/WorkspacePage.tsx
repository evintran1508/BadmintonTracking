import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  Clock,
  Download,
  FileDown,
  Save,
  SlidersHorizontal,
  Trash2,
  Trophy,
  Users,
} from "lucide-react";
import type { CalibPoint, MatchDocument } from "../types/match";
import {
  ANCHOR_OUTSIDE_MESSAGE,
  DURATION_LIMIT_MESSAGE,
  MAX_UPLOAD_BYTES,
  MAX_VIDEO_DURATION_SEC,
  UPLOAD_SIZE_LIMIT_MESSAGE,
  isAnchorOutsideRange,
  workflowErrorMessage,
} from "../../workflow.mjs";
import {
  autoSetupVideo,
  cancelAiProcess,
  deleteActiveMatch,
  fetchActiveMatch,
  fetchSession,
  generateSessionPdf,
  listSessions,
  pollAiProcessStatus,
  pollSessionVideoExport,
  saveSessionMatch,
  startAiProcess,
  startSessionVideoExport,
  updateSessionEdits,
  type SessionItem,
} from "../lib/api";
import { FootworkIcon, RacketSmashIcon, RallyExchangeIcon, ShuttlecockIcon } from "../components/BadmintonIcons";
import {
  computeMatchAnalytics,
  PLAYER_DISTINCT_COLORS,
  type EndReason,
  type SessionEdits,
} from "../lib/matchAnalytics";
import { courtToPx, solveCourtCalibration } from "../lib/projection";
import { createScoreManager, type ScoreState } from "../lib/scoreManager";
import { GroupACharts } from "../components/GroupACharts";
import { GroupBCharts } from "../components/GroupBCharts";
import { SetupPanel, type AssignedPlayerDraft } from "../components/SetupPanel";
import { Card, KpiCard } from "../components/ui";
import { VideoHudStage } from "../components/VideoHudStage";
import { ShotJournal } from "../components/ShotJournal";

declare global {
  interface Window {
    __matchData?: MatchDocument | null;
    __scoreState?: ScoreState;
    __currentFrameIdx?: number;
    __lastHudRenderStats?: any;
    __calibState?: { mode: "doubles" | "singles"; points: CalibPoint[]; reprojErrorM: number; gridDrawn: boolean };
    __assignedPlayers?: AssignedPlayerDraft[];
    __dataDeleted?: boolean;
    __seekToTime?: (targetSec: number) => Promise<void>;
    __toggleMute?: (forceMute?: boolean) => boolean;
    __addCalibPointPx?: (px: number, py: number) => void;
    __moveCalibPointPx?: (idx: number, px: number, py: number) => void;
    __resetCalibValid?: () => void;
    __assignPlayerTap?: (px: number, py: number, name: string, team: "A" | "B") => void;
    __jumpToShot?: (shotIdx: number) => Promise<void>;
    __addMatchPoint?: (team: "A" | "B") => ScoreState;
    __undoMatchPoint?: () => ScoreState;
    __resetMatchScore?: () => ScoreState;
  }
}

const PLAYER_COLORS = PLAYER_DISTINCT_COLORS;

const LEGACY_NAME_MAP: Record<string, string> = {
  foam: "A1",
  blue: "A2",
  "opp 1": "B1",
  "opp 2": "B2",
  kotty: "B2",
  "player a": "A1",
  "player b": "B1",
  "p1 (gần)": "A1",
  "p2 (gần)": "A2",
  "p3 (xa)": "B1",
  "p4 (xa)": "B2",
};

function normalizePlayerName(name: string | undefined, idx: number, mode: "doubles" | "singles" = "doubles"): string {
  const raw = (name || "").trim();
  const mapped = LEGACY_NAME_MAP[raw.toLowerCase()];
  if (mapped) return mapped;
  if (raw) return raw;
  const defaults = mode === "doubles" ? ["A1", "A2", "B1", "B2"] : ["A1", "B1"];
  return defaults[idx] || `VĐV ${idx + 1}`;
}

function readLocalVideoDurationSec(file: File): Promise<number | null> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const v = document.createElement("video");
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const finish = (val: number | null) => {
      if (settled) return;
      settled = true;
      if (timer !== null) clearTimeout(timer);
      v.removeEventListener("loadedmetadata", onLoaded);
      v.removeEventListener("error", onError);
      v.removeAttribute("src");
      v.load();
      URL.revokeObjectURL(url);
      resolve(val);
    };
    const onLoaded = () => finish(Number.isFinite(v.duration) && v.duration > 0 ? v.duration : null);
    const onError = () => finish(null);
    timer = setTimeout(() => finish(null), 4000);
    v.preload = "metadata";
    v.muted = true;
    v.addEventListener("loadedmetadata", onLoaded);
    v.addEventListener("error", onError);
    v.src = url;
  });
}

function getTargetCourtCoords(mode: "doubles" | "singles"): Array<[number, number]> {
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

const ACTIVE_JOB_STORAGE_KEY = "smashlog_active_job_id";
const ACTIVE_DRAFT_STORAGE_KEY = "smashlog_active_draft";

function readStoredJobId(): string | null {
  try {
    return window.sessionStorage.getItem(ACTIVE_JOB_STORAGE_KEY);
  } catch {
    return null;
  }
}

function writeStoredJobId(jobId: string | null | undefined): void {
  try {
    if (jobId) window.sessionStorage.setItem(ACTIVE_JOB_STORAGE_KEY, jobId);
    else window.sessionStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
  } catch {}
}

function readStoredDraft(): any | null {
  try {
    const raw = window.sessionStorage.getItem(ACTIVE_DRAFT_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function writeStoredDraft(draft: any | null): void {
  try {
    if (draft) window.sessionStorage.setItem(ACTIVE_DRAFT_STORAGE_KEY, JSON.stringify(draft));
    else window.sessionStorage.removeItem(ACTIVE_DRAFT_STORAGE_KEY);
  } catch {}
}

export function WorkspacePage({
  sessionId,
  initialTab,
  newMatchNonce = 0,
  onStepChange,
  onOpenHistory,
  onOpenSession,
  onOpenReport,
  onSessionSaved,
}: {
  sessionId: string | null;
  initialTab: string | null;
  newMatchNonce?: number;
  onStepChange?: (step: "upload" | "setup" | "summary") => void;
  onOpenHistory?: () => void;
  onOpenSession?: (sessionId: string) => void;
  onOpenReport: (sessionId: string) => void;
  onSessionSaved: (sessionId: string) => void;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const videoVersionRef = useRef<string | undefined>(undefined);
  const draftIdRef = useRef<string | undefined>(undefined);
  const activeJobIdRef = useRef<string | undefined>(undefined);
  const pollLoopIdRef = useRef<number>(0);
  const isProbingFileRef = useRef(false);
  const scoreMgrRef = useRef(createScoreManager(sessionId || "default"));

  const [matchData, setMatchData] = useState<MatchDocument | null>(null);
  const [isEmpty, setIsEmpty] = useState<boolean>(true);
  const [videoSrc, setVideoSrc] = useState<string>("");
  const [videoMetaDim, setVideoMetaDim] = useState<{ width: number; height: number }>({ width: 1280, height: 720 });
  const [hasUploadedVideo, setHasUploadedVideo] = useState(false);

  const [activeTab, setActiveTab] = useState<"setup" | "summary">(
    initialTab === "summary" ? "summary" : "setup"
  );
  const [isCalibMode, setIsCalibMode] = useState(initialTab === "setup");

  const [mode, setMode] = useState<"doubles" | "singles">("doubles");
  const [autoDetectedMode, setAutoDetectedMode] = useState<"singles" | "doubles" | null>(null);
  const [uploadedFps, setUploadedFps] = useState<number>(30);
  const [videoDurationSec, setVideoDurationSec] = useState<number>(0);
  const [sessionTitle, setSessionTitle] = useState<string>("");
  const [sessionDate, setSessionDate] = useState<string>(() => new Date().toISOString().slice(0, 10));
  const [activeSessionId, setActiveSessionId] = useState<string | null>(sessionId);
  const [recentSessions, setRecentSessions] = useState<SessionItem[]>([]);

  const [calibPoints, setCalibPoints] = useState<CalibPoint[]>([]);
  const [reprojErrorM, setReprojErrorM] = useState<number>(999.0);
  const [gridDrawn, setGridDrawn] = useState<boolean>(false);
  const [assignedPlayers, setAssignedPlayers] = useState<AssignedPlayerDraft[]>([]);
  const [playerAnchorFrame, setPlayerAnchorFrame] = useState<number | null>(null);

  const [uploadStatusText, setUploadStatusText] = useState("Chưa có video. Hãy tải tệp MP4/MOV lên để bắt đầu.");
  const [uploadStatusTone, setUploadStatusTone] = useState<"neutral" | "ok" | "error">("neutral");
  const [uploadProgressPct, setUploadProgressPct] = useState<number | null>(null);

  const [calibStatusText, setCalibStatusText] = useState("Điểm: 0/6 — Chấm hoặc kéo P1–P6 khớp góc sân.");
  const [calibStatusTone, setCalibStatusTone] = useState<"neutral" | "ok" | "error">("neutral");
  const [isAutoDetecting, setIsAutoDetecting] = useState(false);

  const [isProcessHighlight, setIsProcessHighlight] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [pendingSeekSec, setPendingSeekSec] = useState<number | null>(null);

  const [scoreSnapshot, setScoreSnapshot] = useState<ScoreState>(() => ({ ...scoreMgrRef.current.state }));
  const [edits, setEdits] = useState<SessionEdits>({});
  const [savingEdits, setSavingEdits] = useState(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [exportingVideo, setExportingVideo] = useState(false);
  const [exportVideoPct, setExportVideoPct] = useState<number | null>(null);

  const uiStep: "upload" | "setup" | "summary" =
    isEmpty || isUploading ? "upload" : activeTab === "setup" ? "setup" : "summary";
  const analysisFps = hasUploadedVideo ? uploadedFps : matchData?.video?.fps || uploadedFps;
  const maxAnalysisFrames = 0;
  const analysisAnchor = assignedPlayers.length ? playerAnchorFrame : null;
  const anchorOutside = isAnchorOutsideRange(analysisAnchor, 0, maxAnalysisFrames);
  const showAnchorWarning = uiStep === "setup" && anchorOutside && !isAutoDetecting && !isProcessing;

  useEffect(() => {
    onStepChange?.(uiStep);
  }, [uiStep, onStepChange]);

  useEffect(() => {
    if (videoSrc.startsWith("blob:")) return () => URL.revokeObjectURL(videoSrc);
  }, [videoSrc]);

  // Reset to clean Screen 1 when user clicks "+ Trận mới" or "Tải lên"
  useEffect(() => {
    if (newMatchNonce <= 0) return;
    setIsEmpty(true);
    setMatchData(null);
    setVideoSrc("");
    setVideoDurationSec(0);
    setHasUploadedVideo(false);
    videoVersionRef.current = undefined;
    draftIdRef.current = undefined;
    activeJobIdRef.current = undefined;
    pollLoopIdRef.current += 1;
    writeStoredJobId(null);
    writeStoredDraft(null);
    setIsProcessing(false);
    setUploadProgressPct(null);
    setActiveSessionId(null);
    setActiveTab("setup");
    setIsCalibMode(false);
    setAutoDetectedMode(null);
    calibRef.current = [];
    playersRef.current = [];
    window.__assignedPlayers = [];
    setCalibPoints([]);
    setAssignedPlayers([]);
    setGridDrawn(false);
    setReprojErrorM(999.0);
    setIsProcessHighlight(false);
    setUploadStatusText("Chưa có video. Hãy tải tệp MP4/MOV lên để bắt đầu.");
    setUploadStatusTone("neutral");
  }, [newMatchNonce]);

  useEffect(() => {
    listSessions()
      .then((items) => setRecentSessions(items.slice(0, 3)))
      .catch(() => {});
  }, [isEmpty, activeSessionId]);

  const calibRef = useRef<CalibPoint[]>([]);
  const playersRef = useRef<AssignedPlayerDraft[]>([]);
  const modeRef = useRef<"doubles" | "singles">(mode);
  const dimRef = useRef(videoMetaDim);

  useEffect(() => {
    const pts = calibRef.current;
    const solved = pts.length >= 6 ? solveCourtCalibration(pts) : null;
    window.__calibState = {
      mode,
      points: pts,
      reprojErrorM: solved ? solved.reprojErrorM : 999.0,
      gridDrawn: pts.length >= 6,
    };
  }, [calibPoints, mode, reprojErrorM, gridDrawn]);

  useEffect(() => {
    window.__assignedPlayers = playersRef.current;
  }, [assignedPlayers]);

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  useEffect(() => {
    dimRef.current = videoMetaDim;
  }, [videoMetaDim]);

  useEffect(() => {
    window.__matchData = matchData;
  }, [matchData]);

  useEffect(() => {
    window.__scoreState = scoreSnapshot;
  }, [scoreSnapshot]);

  const updateCalibState = useCallback((pts: CalibPoint[], drawn: boolean, err: number) => {
    setCalibPoints(pts);
    setGridDrawn(drawn);
    setReprojErrorM(err);
    calibRef.current = pts;
    window.__calibState = { mode: modeRef.current, points: pts, reprojErrorM: err, gridDrawn: drawn };

    if (pts.length >= 6) {
      if (err > 0.25) {
        setCalibStatusText("Cần kéo lại 4 góc sân cho khớp vạch trắng (6/6 điểm)");
        setCalibStatusTone("error");
      } else {
        setCalibStatusText("Khung sân khớp tốt (6/6 điểm)");
        setCalibStatusTone("ok");
      }
    } else {
      const labels = ["Góc Xa-Trái", "Góc Xa-Phải", "Cọc Lưới Trái", "Cọc Lưới Phải", "Góc Gần-Trái", "Góc Gần-Phải"];
      setCalibStatusText(`Điểm: ${pts.length}/6 — Chấm lên video: ${labels[pts.length] || ""}`);
      setCalibStatusTone("neutral");
    }
  }, []);

  const resumePollingJob = useCallback(
    async (jobId: string | undefined, initialStatus?: any) => {
      const myRun = ++pollLoopIdRef.current;
      activeJobIdRef.current = jobId;
      writeStoredJobId(jobId || null);
      setIsProcessing(true);

      const applyProgress = (st: any) => {
        const pct = typeof st.progress === "number" ? Math.min(100, Math.max(0, st.progress)) : null;
        setUploadProgressPct(pct);
        if (st.status === "QUEUED") {
          setUploadStatusText(
            st.queue_position && st.queue_position > 1
              ? `Đang xếp hàng chờ phân tích (vị trí #${st.queue_position})…`
              : "Đang chuẩn bị phân tích…"
          );
          setUploadStatusTone("neutral");
        } else if (st.status === "PROCESSING") {
          const phase = pct ?? 0;
          setUploadStatusText(
            phase >= 95 ? "Đang tổng hợp thống kê trận đấu…" :
            phase >= 57 ? "Đang theo dõi đường cầu…" :
            phase === 56 ? "Đang đối chiếu vị trí VĐV…" :
            phase > 10 ? "Đang theo dõi di chuyển VĐV…" : "Đang chuẩn bị phân tích…"
          );
          setUploadStatusTone("neutral");
        }
      };

      const finishStatus = (st: any): boolean => {
        if (st.status === "CANCELLED") {
          writeStoredJobId(null);
          setUploadStatusText("Đã hủy phân tích.");
          setUploadStatusTone("neutral");
          return true;
        }
        if (st.status === "COMPLETED" && st.match) {
          writeStoredJobId(null);
          writeStoredDraft(null);
          setMatchData(st.match);
          setIsEmpty(false);
          setIsCalibMode(false);
          setActiveTab("summary");
          if (Number(st.match.video?.duration_sec) > 0) {
            setVideoDurationSec(Number(st.match.video.duration_sec));
          }
          const sfDone = st.match.video?.start_frame || 0;
          if (sfDone > 0) {
            setPendingSeekSec(sfDone / (st.match.video?.fps || analysisFps));
          }
          if (st.session_id) {
            setActiveSessionId(st.session_id);
            onSessionSaved(st.session_id);
          }
          setUploadStatusText(`Hoàn tất phân tích (${st.match.shots.length} cú chạm cầu).`);
          setUploadStatusTone("ok");
          return true;
        }
        return false;
      };

      try {
        if (initialStatus) {
          applyProgress(initialStatus);
          if (finishStatus(initialStatus)) return;
        }
        let pollErrors = 0;
        while (pollLoopIdRef.current === myRun) {
          await new Promise((resolve) => setTimeout(resolve, 1500));
          if (pollLoopIdRef.current !== myRun) return;
          let st: any;
          try {
            st = await pollAiProcessStatus(activeJobIdRef.current);
            pollErrors = 0;
          } catch (pollErr: any) {
            pollErrors += 1;
            if (pollErrors >= 4) throw pollErr;
            continue;
          }
          if (pollLoopIdRef.current !== myRun) return;
          applyProgress(st);
          if (finishStatus(st)) return;
          if (["FAILED", "IDLE", "COMPLETED"].includes(st.status)) {
            writeStoredJobId(null);
            throw new Error(st.error || "Phân tích thất bại");
          }
        }
      } catch (err: any) {
        if (pollLoopIdRef.current === myRun) {
          writeStoredJobId(null);
          setUploadStatusText(workflowErrorMessage(err, "Không thể phân tích video. Hãy thử lại."));
          setUploadStatusTone("error");
        }
      } finally {
        if (pollLoopIdRef.current === myRun) {
          setIsProcessing(false);
          setUploadProgressPct(null);
        }
      }
    },
    [analysisFps, onSessionSaved]
  );

  // Keep active uploaded draft metadata persisted across page reloads while in Setup step
  useEffect(() => {
    if (isEmpty || !hasUploadedVideo || activeSessionId || !videoSrc || videoSrc.startsWith("blob:")) return;
    if (activeTab !== "setup") return;
    writeStoredDraft({
      draft_id: draftIdRef.current,
      video_version: videoVersionRef.current,
      videoUrl: videoSrc,
      width: videoMetaDim.width,
      height: videoMetaDim.height,
      fps: uploadedFps,
      durationSec: videoDurationSec,
      mode,
      title: sessionTitle,
      assignedPlayers,
      anchor_frame_idx: playerAnchorFrame,
    });
  }, [
    isEmpty,
    hasUploadedVideo,
    activeSessionId,
    activeTab,
    videoSrc,
    videoMetaDim,
    uploadedFps,
    videoDurationSec,
    mode,
    sessionTitle,
    assignedPlayers,
    playerAnchorFrame,
  ]);

  // Load match on mount or session change; auto-restore any active job or uploaded draft on reload
  useEffect(() => {
    let active = true;
    setActiveSessionId(sessionId);
    window.__dataDeleted = false;

    const loadLast = new URLSearchParams(window.location.search).get("load") === "last";
    fetchActiveMatch(sessionId, loadLast)
      .then(async (rawDoc) => {
        if (!active) return;
        const docMode: "doubles" | "singles" = rawDoc?.court?.mode === "singles" ? "singles" : "doubles";
        const doc = rawDoc?.players
          ? {
              ...rawDoc,
              players: rawDoc.players.map((p, idx) => ({
                ...p,
                name: normalizePlayerName(p.name, idx, docMode),
              })),
            }
          : rawDoc;
        setMatchData(doc);
        if (doc.empty) {
          if (!sessionId && !loadLast) {
            const savedJobId = readStoredJobId();
            const savedDraft = readStoredDraft();
            let activeSt: any = null;
            try {
              activeSt = await pollAiProcessStatus(savedJobId || undefined);
            } catch {}
            if (!active) return;

            const isLiveJob = activeSt && (activeSt.status === "QUEUED" || activeSt.status === "PROCESSING");
            const isSavedDone = Boolean(savedJobId && activeSt && activeSt.status === "COMPLETED" && activeSt.match);
            if (isLiveJob || isSavedDone) {
              const urlUse = activeSt.videoUrl || savedDraft?.videoUrl || (activeSt.session_id ? `/api/sessions/${encodeURIComponent(activeSt.session_id)}/video` : "");
              if (urlUse) setVideoSrc(urlUse);
              if (typeof activeSt.draft_id === "string") draftIdRef.current = activeSt.draft_id;
              else if (savedDraft?.draft_id) draftIdRef.current = savedDraft.draft_id;
              if (typeof activeSt.video_version === "string") videoVersionRef.current = activeSt.video_version;
              else if (savedDraft?.video_version) videoVersionRef.current = savedDraft.video_version;
              const jMode: "singles" | "doubles" =
                (activeSt.mode || savedDraft?.mode) === "singles" ? "singles" : "doubles";
              modeRef.current = jMode;
              setMode(jMode);
              if (activeSt.title || savedDraft?.title) setSessionTitle(activeSt.title || savedDraft.title);
              if (savedDraft?.width && savedDraft?.height) {
                setVideoMetaDim({ width: savedDraft.width, height: savedDraft.height });
              }
              if (savedDraft?.fps) setUploadedFps(savedDraft.fps);
              if (savedDraft?.durationSec) setVideoDurationSec(savedDraft.durationSec);
              const rawPlayers = Array.isArray(activeSt.initial_players) && activeSt.initial_players.length
                ? activeSt.initial_players.map((p: any, idx: number) => ({
                    id: p.id,
                    name: normalizePlayerName(p.name, idx, jMode),
                    team: p.team,
                    px: p.click_px,
                  }))
                : Array.isArray(savedDraft?.assignedPlayers)
                  ? savedDraft.assignedPlayers
                  : [];
              playersRef.current = rawPlayers;
              window.__assignedPlayers = rawPlayers;
              setAssignedPlayers(rawPlayers);
              const anc = Number.isInteger(activeSt.anchor_frame_idx)
                ? activeSt.anchor_frame_idx
                : savedDraft?.anchor_frame_idx ?? null;
              setPlayerAnchorFrame(rawPlayers.length ? anc : null);
              setHasUploadedVideo(true);
              setIsEmpty(false);
              setIsCalibMode(isLiveJob);
              setActiveTab(isSavedDone ? "summary" : "setup");
              void resumePollingJob(activeSt.job_id || savedJobId || undefined, activeSt);
              return;
            }
            if (savedJobId) writeStoredJobId(null);
            if (savedDraft?.videoUrl) {
              draftIdRef.current = savedDraft.draft_id;
              videoVersionRef.current = savedDraft.video_version;
              const dMode: "singles" | "doubles" = savedDraft.mode === "singles" ? "singles" : "doubles";
              modeRef.current = dMode;
              setMode(dMode);
              setVideoSrc(savedDraft.videoUrl);
              setVideoMetaDim({ width: savedDraft.width || 1280, height: savedDraft.height || 720 });
              setUploadedFps(savedDraft.fps || 30);
              setVideoDurationSec(savedDraft.durationSec || 0);
              if (savedDraft.title) setSessionTitle(savedDraft.title);
              const dPlayers = Array.isArray(savedDraft.assignedPlayers) ? savedDraft.assignedPlayers : [];
              playersRef.current = dPlayers;
              window.__assignedPlayers = dPlayers;
              setAssignedPlayers(dPlayers);
              setPlayerAnchorFrame(dPlayers.length ? savedDraft.anchor_frame_idx ?? null : null);
              setHasUploadedVideo(true);
              setIsEmpty(false);
              setIsCalibMode(true);
              setActiveTab("setup");
              setUploadStatusText("Đã khôi phục video đang thiết lập. Nhấn Phân tích video để tiếp tục.");
              setUploadStatusTone("ok");
              return;
            }
          }
          setIsEmpty(true);
          setVideoSrc("");
          setVideoDurationSec(0);
          calibRef.current = [];
          playersRef.current = [];
          window.__assignedPlayers = [];
          setCalibPoints([]);
          setAssignedPlayers([]);
          setGridDrawn(false);
          setReprojErrorM(999.0);
          setActiveTab(initialTab === "summary" ? "summary" : "setup");
          return;
        }
        setIsEmpty(false);
        modeRef.current = docMode;
        setMode(docMode);
        setVideoMetaDim({ width: doc.video?.width || 1280, height: doc.video?.height || 720 });
        setUploadedFps(doc.video?.fps || 30);
        setVideoDurationSec(Number(doc.video?.duration_sec || 0));
        const startF = doc.video?.start_frame || 0;
        window.__currentFrameIdx = startF;
        if (startF > 0) {
          setPendingSeekSec(startF / (doc.video?.fps || 30));
        }
        if (doc.match_id?.startsWith("mock_")) {
          setVideoSrc("/mock_video.webm");
          setUploadStatusText("Đang hiển thị trận đấu mẫu.");
        } else if (sessionId) {
          setVideoSrc(`/api/sessions/${encodeURIComponent(sessionId)}/video`);
          setHasUploadedVideo(true);
          setUploadStatusText(`Đã tải trận đấu (${doc.shots?.length || 0} cú chạm cầu).`);
          fetchSession(sessionId)
            .then((meta) => {
              if (!active || !meta) return;
              if (meta.title) setSessionTitle(meta.title);
              if (meta.played_at) setSessionDate(String(meta.played_at).slice(0, 10));
              if (meta.edits) setEdits(meta.edits);
            })
            .catch(() => {});
        } else {
          setVideoSrc("/uploaded_input.mp4");
          setHasUploadedVideo(true);
        }

        const isMockSetupTest = Boolean(doc.match_id?.startsWith("mock_") && initialTab === "setup");
        if (doc.court?.calib_points?.length >= 4 && !isMockSetupTest) {
          const pts = doc.court.calib_points;
          const { reprojErrorM: err } = solveCourtCalibration(pts);
          calibRef.current = pts;
          updateCalibState(pts, true, err);
          const f0 = doc.frames?.[0]?.players || {};
          const pInit: AssignedPlayerDraft[] = (doc.players || [])
            .map((p) => {
              const pf = f0[p.id];
              return pf?.foot_px ? { id: p.id, name: p.name, team: p.team, px: [...pf.foot_px] as [number, number] } : null;
            })
            .filter((x): x is AssignedPlayerDraft => x !== null);
          playersRef.current = pInit;
          setPlayerAnchorFrame(doc.video?.start_frame ?? 0);
          window.__assignedPlayers = pInit;
          setAssignedPlayers(pInit);
        } else if (isMockSetupTest) {
          calibRef.current = [];
          playersRef.current = [];
          window.__assignedPlayers = [];
          updateCalibState([], false, 999.0);
          setAssignedPlayers([]);
        }

        if (initialTab === "summary") {
          setActiveTab("summary");
          setIsCalibMode(false);
        } else if (initialTab === "setup") {
          setActiveTab("setup");
          setIsCalibMode(true);
        } else {
          setActiveTab("summary");
          setIsCalibMode(false);
        }
      })
      .catch((err) => {
        if (active) {
          setUploadStatusText(workflowErrorMessage(err, "Không mở được phiên phân tích. Hãy thử lại."));
          setUploadStatusTone("error");
        }
      });

    return () => {
      active = false;
    };
  }, [sessionId, initialTab, updateCalibState]);

  // Register deterministic window helpers for Playwright & keyboard shortcuts
  useEffect(() => {
    window.__addCalibPointPx = (px: number, py: number) => {
      const curMode = modeRef.current;
      const targets = getTargetCourtCoords(curMode);
      const cur = calibRef.current;
      if (cur.length >= 6) return;
      const next = [...cur, { px: [px, py] as [number, number], court_m: targets[cur.length] }];
      const solved = next.length >= 6 ? solveCourtCalibration(next) : { reprojErrorM: 999.0 };
      calibRef.current = next;
      updateCalibState(next, next.length >= 6, solved.reprojErrorM);
      setIsCalibMode(true);
    };

    window.__moveCalibPointPx = (idx: number, px: number, py: number) => {
      const cur = calibRef.current;
      if (!cur[idx]) return;
      const next = cur.map((pt, i) => (i === idx ? { ...pt, px: [px, py] as [number, number] } : pt));
      const solved = next.length >= 6 ? solveCourtCalibration(next) : { reprojErrorM: 999.0 };
      calibRef.current = next;
      updateCalibState(next, next.length >= 6, solved.reprojErrorM);
    };

    window.__resetCalibValid = () => {
      const { width: vw, height: vh } = dimRef.current;
      const curMode = modeRef.current;
      const w = curMode === "doubles" ? 6.1 : 5.18;
      let rawPts: Array<[number, number]>;
      if (vw === 886 && vh === 1920) {
        rawPts = [
          [230, 760],
          [656, 760],
          [171.84, 1014.44],
          [714.16, 1014.44],
          [70, 1460],
          [816, 1460],
        ];
      } else {
        const p1: [number, number] = [vw * 0.26, vh * 0.44];
        const p2: [number, number] = [vw * 0.74, vh * 0.44];
        const p5: [number, number] = [vw * 0.08, vh * 0.88];
        const p6: [number, number] = [vw * 0.92, vh * 0.88];
        const { H } = solveCourtCalibration([
          { px: p1, court_m: [0, 0] },
          { px: p2, court_m: [w, 0] },
          { px: p5, court_m: [0, 13.4] },
          { px: p6, court_m: [w, 13.4] },
        ]);
        rawPts = [p1, p2, courtToPx(H, 0.0, 6.7), courtToPx(H, w, 6.7), p5, p6];
      }
      const targets = getTargetCourtCoords(curMode);
      const next: CalibPoint[] = rawPts.map((px, idx) => ({ px, court_m: targets[idx] }));
      const solved = solveCourtCalibration(next);
      calibRef.current = next;
      updateCalibState(next, true, solved.reprojErrorM);
      setIsCalibMode(true);
    };

    window.__assignPlayerTap = (px: number, py: number, name: string, team: "A" | "B") => {
      if (!playersRef.current.length) {
        const curTime = videoRef.current?.currentTime || 0;
        const curF = Math.round(curTime * (hasUploadedVideo ? uploadedFps : matchData?.video?.fps || uploadedFps));
        setPlayerAnchorFrame(curTime > 0 ? curF : (window.__currentFrameIdx ?? 0));
      }
      const availableId = ["p1", "p2", "p3", "p4"].find((id) => !playersRef.current.some((p) => p.id === id));
      if (!availableId) return;
      const next = [
        ...playersRef.current,
        { id: availableId, name, team, px: [px, py] as [number, number] },
      ];
      playersRef.current = next;
      window.__assignedPlayers = next;
      setAssignedPlayers(next);
    };

    window.__jumpToShot = async (shotIdx: number) => {
      const m = window.__matchData;
      if (!m) return;
      const shot = m.shots.find((s) => s.idx === Number(shotIdx));
      if (!shot) return;
      setIsCalibMode(false);
      const sf = m.video?.start_frame || 0;
      const timeSec = (sf + shot.frame) / (m.video?.fps || 30);
      setPendingSeekSec(timeSec);
      await window.__seekToTime?.(timeSec);
    };

    window.__addMatchPoint = (team: "A" | "B") => {
      const st = scoreMgrRef.current.addPoint(team, window.__currentFrameIdx || 0, videoRef.current?.currentTime || 0);
      setScoreSnapshot({ ...st });
      return st;
    };
    window.__undoMatchPoint = () => {
      const st = scoreMgrRef.current.undo();
      setScoreSnapshot({ ...st });
      return st;
    };
    window.__resetMatchScore = () => {
      const st = scoreMgrRef.current.reset();
      setScoreSnapshot({ ...st });
      return st;
    };
  }, [updateCalibState]);

  const applyDetectedPlayers = (data: any, detectedMode: "doubles" | "singles", fps: number) => {
    const anchor = data.anchor_frame_idx;
    const detected = Number.isInteger(anchor) && anchor >= 0 && Array.isArray(data.initial_players)
      ? data.initial_players : [];
    const next = detected.map((p: any, idx: number) => ({
      id: p.id,
      name: normalizePlayerName(p.name, idx, detectedMode),
      team: p.team,
      px: p.click_px,
    }));
    playersRef.current = next;
    window.__assignedPlayers = next;
    setAssignedPlayers(next);
    setPlayerAnchorFrame(next.length ? anchor : null);
    setPendingSeekSec((next.length ? anchor : Number(data.best_frame_idx || 0)) / fps);
    return next.length;
  };

  const applyUploadedVideoData = (data: any) => {
    videoVersionRef.current = typeof data.video_version === "string" ? data.video_version : undefined;
    draftIdRef.current = typeof data.draft_id === "string" ? data.draft_id : undefined;
    setUploadProgressPct(null);
    const vidFps = data.fps || 30;
    setUploadedFps(vidFps);
    if (Number(data.durationSec) > 0) {
      setVideoDurationSec(Number(data.durationSec));
    }
    const detectedMode: "singles" | "doubles" = data.mode === "singles" ? "singles" : "doubles";
    modeRef.current = detectedMode;
    setMode(detectedMode);
    setAutoDetectedMode(data.auto_detected_mode ? detectedMode : null);

    if (data.videoUrl) setVideoSrc(data.videoUrl);
    setVideoMetaDim({ width: data.width || 1280, height: data.height || 720 });

    const courtDetected = Array.isArray(data.calib_points) && data.calib_points.length === 6 && !data.fallback_manual;
    if (courtDetected) {
      const { reprojErrorM: err } = solveCourtCalibration(data.calib_points);
      updateCalibState(data.calib_points, true, err);
    } else {
      updateCalibState([], false, 999.0);
    }

    const playerCount = applyDetectedPlayers(data, detectedMode, vidFps);

    setHasUploadedVideo(true);
    setIsCalibMode(true);
    setIsProcessHighlight(true);
    const modeLabel = detectedMode === "singles" ? "Đánh đơn (1v1)" : "Đánh đôi (2v2)";
    setUploadStatusText(
      playerCount > 0
        ? `Đã nhận diện ${playerCount} VĐV · ${modeLabel}. Nhấn Phân tích video để bắt đầu.`
        : `Đã tải video · ${modeLabel}. Nhấp lên người chơi để gán hoặc nhấn Phân tích video.`
    );
    setUploadStatusTone("ok");
  };

  const handleFileSelected = async (file: File) => {
    if (isUploading || isAutoDetecting || isProcessing || isProbingFileRef.current) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setUploadStatusText(UPLOAD_SIZE_LIMIT_MESSAGE);
      setUploadStatusTone("error");
      return;
    }
    isProbingFileRef.current = true;
    let localDurationSec: number | null = null;
    try {
      localDurationSec = await readLocalVideoDurationSec(file);
    } finally {
      isProbingFileRef.current = false;
    }
    if (localDurationSec !== null && localDurationSec > MAX_VIDEO_DURATION_SEC) {
      setUploadStatusText(DURATION_LIMIT_MESSAGE);
      setUploadStatusTone("error");
      return;
    }
    setIsEmpty(false);
    setIsUploading(true);
    setActiveTab("setup");
    setIsProcessHighlight(false);
    setPendingSeekSec(null);
    const localBlob = URL.createObjectURL(file);
    setVideoSrc(localBlob);
    if (!sessionTitle.trim()) {
      const cleanName = file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim();
      if (cleanName && !/^\d[\d\s]{10,}$/.test(cleanName)) setSessionTitle(cleanName);
    }

    const CHUNK_BYTES = 8 * 1024 * 1024;
    const ext = file.name.includes(".") ? file.name.slice(file.name.lastIndexOf(".")) : ".mp4";

    setUploadProgressPct(0);
    setUploadStatusText("Đang tải video…");
    setUploadStatusTone("neutral");

    const beginSetup = () => {
      setUploadProgressPct(null);
      setUploadStatusText("Đang chuẩn bị video và dò khung sân…");
    };
    const failUpload = (err: unknown) => {
      setIsUploading(false);
      setUploadProgressPct(null);
      setIsEmpty(true);
      setUploadStatusText(workflowErrorMessage(err, "Tải video thất bại. Hãy thử lại."));
      setUploadStatusTone("error");
    };

    if (file.size > CHUNK_BYTES) {
      try {
        const uploadId = `up_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
        const totalChunks = Math.ceil(file.size / CHUNK_BYTES);
        for (let i = 0; i < totalChunks; i++) {
          const start = i * CHUNK_BYTES;
          const end = Math.min(file.size, start + CHUNK_BYTES);
          const res = await fetch(
            `/api/upload-chunk?id=${encodeURIComponent(uploadId)}&index=${i}&total=${totalChunks}&ext=${encodeURIComponent(ext)}`,
            { method: "POST", body: file.slice(start, end), signal: AbortSignal.timeout(300_000) }
          );
          const data = await res.json().catch(() => null);
          if (!res.ok || !data?.ok) throw new Error(data?.error || `HTTP ${res.status}`);
          setUploadProgressPct(Math.round((end / file.size) * 100));
        }

        beginSetup();
        const compRes = await fetch("/api/upload-complete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id: uploadId, total: totalChunks, ext, mode: "auto" }),
          signal: AbortSignal.timeout(300_000),
        });
        const complete = await compRes.json().catch(() => null);
        if (!compRes.ok || !complete?.ok) throw new Error(complete?.error || `HTTP ${compRes.status}`);

        const statusSignal = AbortSignal.timeout(420_000);
        while (true) {
          await new Promise((resolve) => setTimeout(resolve, 1250));
          const res = await fetch(`/api/upload-status?id=${encodeURIComponent(uploadId)}`, { signal: statusSignal });
          const job = await res.json().catch(() => null);
          if (!res.ok || !job?.ok || job.status === "FAILED") {
            throw new Error(job?.error || `HTTP ${res.status}`);
          }
          if (job.status === "COMPLETED" && job.result) {
            setIsUploading(false);
            applyUploadedVideoData(job.result);
            break;
          }
        }
      } catch (err) {
        failUpload(err);
      }
      return;
    }

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/upload-video?ext=${encodeURIComponent(ext)}`);
    xhr.timeout = 420_000;
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      setUploadProgressPct(event.lengthComputable && event.total > 0 ? Math.round(event.loaded * 100 / event.total) : null);
    };
    xhr.upload.onload = beginSetup;
    xhr.onload = () => {
      if (xhr.status !== 200 || !xhr.response?.ok) {
        failUpload(xhr.response?.error || xhr.status);
        return;
      }
      setIsUploading(false);
      applyUploadedVideoData(xhr.response);
    };
    xhr.onerror = failUpload;
    xhr.ontimeout = () => failUpload("quá thời gian tải video");
    xhr.send(file);
  };

  const handleModeChange = (nextMode: "doubles" | "singles") => {
    if (nextMode === modeRef.current) return;
    modeRef.current = nextMode;
    setMode(nextMode);
    setAutoDetectedMode(null);
    const targets = getTargetCourtCoords(nextMode);
    if (calibRef.current.length > 0) {
      const updated = calibRef.current.map((p, idx) => ({ ...p, court_m: targets[idx] || p.court_m }));
      const { reprojErrorM: err } = updated.length >= 6 ? solveCourtCalibration(updated) : { reprojErrorM: 999 };
      calibRef.current = updated;
      updateCalibState(updated, updated.length >= 6, err);
    }
    // Adjust seeded players cleanly to match singles (2) or doubles (4)
    const curP = playersRef.current;
    if (nextMode === "singles" && curP.length > 2) {
      const pA = curP.find((p) => p.team === "A") || curP[0];
      const pB = curP.find((p) => p.team === "B") || curP[curP.length - 1];
      const nextP = [
        { ...pA, id: "p1", name: pA.name || "A1", team: "A" as const },
        { ...pB, id: "p3", name: pB.name || "B1", team: "B" as const },
      ];
      playersRef.current = nextP;
      window.__assignedPlayers = nextP;
      setAssignedPlayers(nextP);
    } else if (nextMode === "doubles" && curP.length === 2) {
      const pA = curP.find((p) => p.team === "A") || curP[0];
      const pB = curP.find((p) => p.team === "B") || curP[1];
      const nextP: AssignedPlayerDraft[] = [
        { ...pA, id: "p1", name: pA.name || "A1", team: "A" },
        { ...pB, id: "p3", name: pB.name || "B1", team: "B" },
      ];
      playersRef.current = nextP;
      window.__assignedPlayers = nextP;
      setAssignedPlayers(nextP);
    }
  };

  const handleAutoDetect = async () => {
    if (isAutoDetecting || isProcessing || isUploading) return;
    setIsAutoDetecting(true);
    setUploadStatusText("Đang nhận diện VĐV…");
    setUploadStatusTone("neutral");
    try {
      const fps = analysisFps;
      const curF = Math.round((videoRef.current?.currentTime || 0) * fps);
      const data = await autoSetupVideo({
        mode,
        useUploadedVideo: hasUploadedVideo,
        draft_id: draftIdRef.current,
        video_version: videoVersionRef.current,
        currentFrame: curF,
        max_frames: 0,
      });
      if (isAnchorOutsideRange(data.anchor_frame_idx, 0, maxAnalysisFrames)) {
        throw new Error(ANCHOR_OUTSIDE_MESSAGE);
      }
      if (Array.isArray(data.calib_points) && data.calib_points.length === 6 && !data.fallback_manual) {
        const { reprojErrorM: err } = solveCourtCalibration(data.calib_points);
        updateCalibState(data.calib_points, true, err);
      } else {
        updateCalibState([], false, 999.0);
      }
      const playerCount = applyDetectedPlayers(data, modeRef.current, fps);
      if (Number(data.durationSec) > 0) {
        setVideoDurationSec(Number(data.durationSec));
      }
      setIsCalibMode(true);
      setIsProcessHighlight(true);
      setUploadStatusText(`Đã nhận diện ${playerCount} VĐV. Nhấn Phân tích video để bắt đầu.`);
      setUploadStatusTone("ok");
    } catch (err: any) {
      setIsCalibMode(true);
      setUploadStatusText(workflowErrorMessage(err, "Không thể nhận diện VĐV. Hãy thử lại hoặc nhấp chọn trực tiếp."));
      setUploadStatusTone("error");
    } finally {
      setIsAutoDetecting(false);
    }
  };

  const handleStartProcess = async () => {
    if (!canProcess || isAutoDetecting || isProcessing) return;
    setIsProcessing(true);
    setIsProcessHighlight(false);
    setUploadProgressPct(null);
    setUploadStatusText("Đang chuẩn bị phân tích…");
    setUploadStatusTone("neutral");

    try {
      const startRes = await startAiProcess({
        mode,
        max_frames: 0,
        start_frame: 0,
        anchor_frame_idx: analysisAnchor,
        draft_id: draftIdRef.current,
        video_version: videoVersionRef.current,
        title: sessionTitle.trim() || undefined,
        calib_points: [],
        initial_players: assignedPlayers.map((p, i) => ({
          id: p.id,
          name: p.name,
          team: p.team,
          color: PLAYER_COLORS[i % PLAYER_COLORS.length],
          click_px: p.px,
        })),
      });
      const jid = typeof startRes?.job_id === "string" ? startRes.job_id : undefined;
      await resumePollingJob(jid, startRes);
    } catch (err: any) {
      writeStoredJobId(null);
      setUploadStatusText(workflowErrorMessage(err, "Không thể phân tích video. Hãy thử lại."));
      setUploadStatusTone("error");
      setIsProcessing(false);
      setUploadProgressPct(null);
    }
  };

  const handleEditRally = (rallyId: number, patch: { winner_team?: "A" | "B"; end_reason?: EndReason }) => {
    setEdits((prev) => ({
      ...prev,
      rally_overrides: {
        ...(prev.rally_overrides || {}),
        [String(rallyId)]: {
          ...(prev.rally_overrides?.[String(rallyId)] || {}),
          ...patch,
        },
      },
    }));
  };

  const handleSaveSession = async () => {
    if (!matchData || (matchData as { empty?: boolean }).empty) return;
    setSavingEdits(true);
    setSaveMessage(null);
    try {
      if (activeSessionId && !activeSessionId.startsWith("mock_")) {
        await updateSessionEdits(activeSessionId, { ...edits, title: sessionTitle || undefined });
        setSaveMessage("Đã lưu chỉnh sửa vào lịch sử trận đấu.");
      } else {
        const saved = await saveSessionMatch({
          match: matchData,
          title: sessionTitle.trim() || `Buổi tập ${new Date().toISOString().slice(0, 10)}`,
        });
        setActiveSessionId(saved.session_id);
        onSessionSaved(saved.session_id);
        setSaveMessage(`Đã lưu buổi mới: ${saved.title}`);
      }
    } catch (err: any) {
      setSaveMessage(`Lỗi lưu: ${err?.message || err}`);
    } finally {
      setSavingEdits(false);
    }
  };

  const handleExportPdf = async () => {
    const sid = activeSessionId || (matchData?.match_id?.startsWith("mock_") ? "mock_match_001" : null);
    if (!sid) return;
    if (sid === "mock_match_001") {
      onOpenReport(sid);
      return;
    }
    try {
      const res = await generateSessionPdf(sid);
      window.open(res.pdf_url, "_blank");
    } catch {
      onOpenReport(sid);
    }
  };

  const handleDownloadHudVideo = async () => {
    if (exportingVideo || !matchData || (matchData as { empty?: boolean }).empty) return;
    setExportingVideo(true);
    setExportVideoPct(0);
    setSaveMessage(null);
    try {
      let sid = activeSessionId || (matchData.match_id?.startsWith("mock_") ? "mock_match_001" : null);
      if (!sid) {
        const saved = await saveSessionMatch({
          match: matchData,
          title: sessionTitle.trim() || `Trận đấu ${new Date().toISOString().slice(0, 10)}`,
        });
        sid = saved.session_id;
        setActiveSessionId(sid);
        onSessionSaved(sid);
      }
      let st = await startSessionVideoExport(sid);
      while (st.status === "EXPORTING") {
        setExportVideoPct(typeof st.progress === "number" ? st.progress : null);
        await new Promise((r) => setTimeout(r, 1000));
        st = await pollSessionVideoExport(sid);
      }
      if (st.status === "READY" && st.video_url) {
        const link = document.createElement("a");
        link.href = st.video_url;
        link.download = `${sid}_smashlog.mp4`;
        document.body.appendChild(link);
        link.click();
        link.remove();
        setSaveMessage("Video phân tích đã sẵn sàng tải về.");
      } else {
        throw new Error(st.error || "Không xuất được video");
      }
    } catch (err: any) {
      setSaveMessage(err?.message || "Không xuất được video. Hãy thử lại.");
    } finally {
      setExportingVideo(false);
      setExportVideoPct(null);
    }
  };

  const handleDeleteData = async () => {
    window.__dataDeleted = true;
    await deleteActiveMatch().catch(() => {});
    setMatchData(null);
    setIsEmpty(true);
    setVideoSrc("");
    setVideoDurationSec(0);
    setIsCalibMode(false);
    calibRef.current = [];
    playersRef.current = [];
    window.__assignedPlayers = [];
    setAssignedPlayers([]);
    updateCalibState([], false, 999.0);
    setActiveTab("setup");
    setUploadStatusText("Đã xóa dữ liệu trận đấu. Tải video mới để bắt đầu.");
    setUploadStatusTone("neutral");
  };

  const analytics = useMemo(() => {
    if (!matchData || (matchData as any).empty || !matchData.players?.length) return null;
    return computeMatchAnalytics(matchData, edits);
  }, [matchData, edits]);

  const canProcess = !isEmpty && Boolean(videoSrc) && !anchorOutside;

  const teamALabel = useMemo(() => {
    if (analytics?.players) {
      return analytics.players.filter((p) => p.team === "A").map((p) => p.name).join(" / ") || "Đội A";
    }
    return assignedPlayers.filter((p) => p.team === "A").map((p) => p.name).join(" / ") || "Đội A";
  }, [analytics, assignedPlayers]);

  const teamBLabel = useMemo(() => {
    if (analytics?.players) {
      return analytics.players.filter((p) => p.team === "B").map((p) => p.name).join(" / ") || "Đội B";
    }
    return assignedPlayers.filter((p) => p.team === "B").map((p) => p.name).join(" / ") || "Đội B";
  }, [analytics, assignedPlayers]);

  return (
    <div className="flex flex-col gap-5">
      {/* Top Hero / 3-Step Indicator matching SmashLog Screens 1–3 */}
      {uiStep === "upload" ? (
        <div className="flex flex-col items-center text-center gap-3 pt-1">
          <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
            Tải video trận đấu cầu lông
          </h1>
          <p className="text-xs sm:text-sm text-slate-600 max-w-xl leading-relaxed">
            Tự động nhận diện thể thức đánh đơn hoặc đôi, quỹ đạo cầu, vị trí người chơi, thống kê các cú Smash,
            Drop, Clear và bản đồ di chuyển chuẩn xác.
          </p>
          <div className="inline-flex items-center gap-2 sm:gap-4 px-4 py-2 rounded-full bg-white border border-slate-200 shadow-2xs text-xs font-semibold">
            <span className="inline-flex items-center gap-1.5 text-red-700">
              <span className="w-5 h-5 rounded-full bg-red-600 text-white text-[11px] flex items-center justify-center">
                1
              </span>
              Tải video
            </span>
            <span className="w-6 h-px bg-slate-200" />
            <span className="inline-flex items-center gap-1.5 text-slate-400">
              <span className="w-5 h-5 rounded-full bg-slate-100 text-slate-500 text-[11px] flex items-center justify-center">
                2
              </span>
              Thông tin trận
            </span>
            <span className="w-6 h-px bg-slate-200" />
            <span className="inline-flex items-center gap-1.5 text-slate-400">
              <span className="w-5 h-5 rounded-full bg-slate-100 text-slate-500 text-[11px] flex items-center justify-center">
                3
              </span>
              Xem kết quả
            </span>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-3 gap-2 sm:gap-3">
          <button
            type="button"
            onClick={() => {
              setIsEmpty(true);
              setVideoSrc("");
              setIsCalibMode(false);
            }}
            className="flex flex-col sm:flex-row items-center text-center sm:text-left gap-1 sm:gap-2.5 px-2 sm:px-3 py-2 sm:py-2.5 rounded-xl bg-white border border-slate-200 hover:border-slate-300 transition"
          >
            <span className="w-6 h-6 rounded-full bg-emerald-100 text-emerald-700 flex items-center justify-center shrink-0">
              <Check className="w-3.5 h-3.5 stroke-[2.5]" />
            </span>
            <div className="min-w-0">
              <div className="text-[10px] font-bold uppercase text-slate-400">BƯỚC 1</div>
              <div className="text-xs font-bold text-slate-800 truncate">
                <span className="sm:hidden">Tải video</span>
                <span className="hidden sm:inline">Tải video lên</span>
              </div>
            </div>
          </button>

          <button
            id="tab-btn-setup"
            type="button"
            onClick={() => {
              setActiveTab("setup");
              setIsCalibMode(true);
            }}
            className={`flex flex-col sm:flex-row items-center text-center sm:text-left gap-1 sm:gap-2.5 px-2 sm:px-3 py-2 sm:py-2.5 rounded-xl bg-white border transition ${
              uiStep === "setup"
                ? "border-b-2 border-b-red-600 border-slate-200 shadow-2xs"
                : "border-slate-200 hover:border-slate-300"
            }`}
          >
            <span
              className={`w-6 h-6 rounded-full flex items-center justify-center text-xs font-bold shrink-0 ${
                uiStep === "summary"
                  ? "bg-emerald-100 text-emerald-700"
                  : "bg-red-600 text-white"
              }`}
            >
              {uiStep === "summary" ? <Check className="w-3.5 h-3.5 stroke-[2.5]" /> : "2"}
            </span>
            <div className="min-w-0">
              <div className={`text-[10px] font-bold uppercase ${uiStep === "setup" ? "text-red-600" : "text-slate-400"}`}>
                BƯỚC 2
              </div>
              <div className="text-xs font-bold text-slate-900 truncate">
                <span className="sm:hidden">Thiết lập</span>
                <span className="hidden sm:inline">Thông tin trận đấu</span>
              </div>
            </div>
          </button>

          <button
            id="tab-btn-summary"
            type="button"
            onClick={() => {
              setActiveTab("summary");
              setIsCalibMode(false);
            }}
            className={`flex flex-col sm:flex-row items-center text-center sm:text-left gap-1 sm:gap-2.5 px-2 sm:px-3 py-2 sm:py-2.5 rounded-xl bg-white border transition ${
              uiStep === "summary"
                ? "border-b-2 border-b-red-600 border-slate-200 shadow-2xs"
                : "border-slate-200 hover:border-slate-300"
            }`}
          >
            <span
              className={`w-6 h-6 rounded-full flex items-center justify-center text-xs font-bold shrink-0 ${
                uiStep === "summary" ? "bg-red-600 text-white" : "bg-slate-100 text-slate-500"
              }`}
            >
              3
            </span>
            <div className="min-w-0">
              <div className={`text-[10px] font-bold uppercase ${uiStep === "summary" ? "text-red-600" : "text-slate-400"}`}>
                BƯỚC 3
              </div>
              <div className="text-xs font-bold text-slate-900 truncate">
                <span className="sm:hidden">Kết quả</span>
                <span className="hidden sm:inline">Xem kết quả</span>
              </div>
            </div>
          </button>
        </div>
      )}

      {/* Match Header Card in Step 3 Results (No Score!) */}
      {uiStep === "summary" && analytics && matchData ? (
        <Card className="p-4 sm:p-5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-col gap-1.5 min-w-0">
            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              <span className="px-2 py-0.5 rounded bg-red-50 text-red-700 border border-red-200 font-bold uppercase">
                {matchData.court?.mode === "singles" ? "Đánh đơn (1v1)" : "Đánh đôi (2v2)"}
              </span>
              <span className="text-slate-500 font-medium">{sessionDate}</span>
              <span className="text-slate-400">•</span>
              <span className="text-slate-500 font-medium">
                {matchData.video?.duration_sec || 0}s
              </span>
            </div>
            <h1 className="text-lg sm:text-xl font-extrabold text-slate-900 truncate">
              {sessionTitle.trim() || `${teamALabel} vs ${teamBLabel}`}
            </h1>
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
              <span className="inline-flex items-center gap-1.5 font-semibold text-slate-900">
                <span className="w-2 h-2 rounded-full bg-red-600" /> {teamALabel}
              </span>
              <span className="text-slate-400 font-bold">vs</span>
              <span className="inline-flex items-center gap-1.5 font-semibold text-slate-700">
                <span className="w-2 h-2 rounded-full bg-slate-700" /> {teamBLabel}
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {saveMessage ? <span className="text-xs text-red-700 font-medium">{saveMessage}</span> : null}
            <button
              type="button"
              onClick={() => {
                setActiveTab("setup");
                setIsCalibMode(true);
              }}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-xl"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" /> Chỉnh sửa thiết lập
            </button>
            <button
              type="button"
              disabled={savingEdits}
              onClick={handleSaveSession}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold bg-white hover:bg-slate-50 text-slate-800 border border-slate-200 rounded-xl"
            >
              <Save className="w-3.5 h-3.5 text-red-600" /> {savingEdits ? "Đang lưu..." : "Lưu vào lịch sử"}
            </button>
            <button
              id="btn-download-video"
              type="button"
              disabled={exportingVideo}
              onClick={handleDownloadHudVideo}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold bg-white hover:bg-slate-50 text-slate-800 border border-slate-200 rounded-xl disabled:opacity-60"
            >
              <Download className="w-3.5 h-3.5 text-red-600" />
              {exportingVideo
                ? `Đang xuất${exportVideoPct !== null ? ` ${exportVideoPct}%` : "..."}`
                : "Tải video"}
            </button>
            <button
              type="button"
              onClick={handleExportPdf}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-red-600 hover:bg-red-700 text-white rounded-xl shadow-xs"
            >
              <FileDown className="w-3.5 h-3.5" /> Xuất PDF
            </button>
            <button
              id="btn-delete-data"
              type="button"
              onClick={handleDeleteData}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold text-red-600 bg-red-50 hover:bg-red-100 border border-red-200 rounded-xl"
              title="Xóa dữ liệu trận hiện tại"
            >
              <Trash2 className="w-3.5 h-3.5" /> Xóa
            </button>
          </div>
        </Card>
      ) : null}

      {/* Core Stage Container (VideoHudStage stays stably mounted across Upload / Setup / Results!) */}
      <div
        className={
          uiStep === "setup"
            ? "grid grid-cols-1 lg:grid-cols-12 gap-5 items-start"
            : uiStep === "upload"
              ? "max-w-3xl mx-auto w-full flex flex-col gap-5"
              : "grid grid-cols-1 items-start gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(300px,1fr)]"
        }
      >
        <div className={uiStep === "setup" ? "lg:col-span-7 flex min-w-0 flex-col gap-3" : "flex min-w-0 flex-col gap-3"}>
          <VideoHudStage
            videoRef={videoRef}
            matchData={matchData}
            isEmpty={isEmpty}
            isUploading={isUploading}
            videoSrc={videoSrc}
            videoMetaDim={videoMetaDim}
            videoFps={uploadedFps}
            pendingSeekSec={pendingSeekSec}
            onPendingSeekApplied={() => setPendingSeekSec(null)}
            onVideoDurationChange={(dur) => setVideoDurationSec((prev) => (dur > 0 ? dur : prev))}
            isCalibMode={isCalibMode}
            calibPoints={calibPoints}
            assignedPlayers={assignedPlayers}
            playerAnchorFrame={assignedPlayers.length ? playerAnchorFrame : null}
            onSeekToPlayerAnchor={() => {
              if (playerAnchorFrame !== null) setPendingSeekSec(playerAnchorFrame / (matchData?.video?.fps || uploadedFps));
            }}
            mode={mode}
            scoreState={scoreSnapshot}
            onSetCalibPoints={(pts, drawn, err) => {
              calibRef.current = pts;
              updateCalibState(pts, drawn, err);
            }}
            onSetAssignedPlayers={(players) => {
              playersRef.current = players;
              window.__assignedPlayers = players;
              setAssignedPlayers(players);
            }}
            onAddPoint={(team, f, t) => {
              const st = scoreMgrRef.current.addPoint(team, f, t);
              setScoreSnapshot({ ...st });
            }}
            onUndoPoint={() => {
              const st = scoreMgrRef.current.undo();
              setScoreSnapshot({ ...st });
            }}
            onResetScore={() => {
              const st = scoreMgrRef.current.reset();
              setScoreSnapshot({ ...st });
            }}
            onSyncScoreAtFrame={(fIdx) => {
              if (!matchData?.rallies || scoreMgrRef.current.state.manualOverride) return;
              const prevA = scoreMgrRef.current.state.teamA;
              const prevB = scoreMgrRef.current.state.teamB;
              const st = scoreMgrRef.current.syncFromRallies(matchData.rallies, fIdx);
              if (st.teamA !== prevA || st.teamB !== prevB) {
                setScoreSnapshot({ ...st });
              }
            }}
            onDropFile={handleFileSelected}
          />

          {/* Step 2: Clean Match Metadata Cards under Video */}
          {uiStep === "setup" ? (
            <div className="grid grid-cols-2 gap-2.5">
              <Card className="p-3 flex items-center gap-2.5">
                <span className="w-8 h-8 rounded-lg bg-red-50 text-red-600 flex items-center justify-center shrink-0">
                  <Clock className="w-4 h-4" />
                </span>
                <div className="min-w-0">
                  <div className="text-[10px] font-medium text-slate-500">Thời lượng video</div>
                  <div className="font-num text-base font-bold text-slate-900">
                    {videoDurationSec > 0 ? `${Math.round(videoDurationSec)} giây` : "--"}
                  </div>
                </div>
              </Card>
              <Card className="p-3 flex items-center gap-2.5">
                <span className="w-8 h-8 rounded-lg bg-slate-100 text-slate-700 flex items-center justify-center shrink-0">
                  <Users className="w-4 h-4" />
                </span>
                <div className="min-w-0">
                  <div className="text-[10px] font-medium text-slate-500">Thể thức thi đấu</div>
                  <div className="text-xs font-bold text-slate-900 truncate">
                    {mode === "singles" ? "Đánh đơn (1 vs 1)" : "Đánh đôi (2 vs 2)"}
                  </div>
                </div>
              </Card>
            </div>
          ) : null}
        </div>

        {uiStep === "summary" && matchData?.frames.length ? (
          <ShotJournal key={matchData.match_id} match={matchData} onSeek={(idx) => window.__jumpToShot?.(idx)} />
        ) : null}
        {/* SetupPanel renders in Right Col during Setup, or compactly below Dropzone on Upload */}
        {uiStep !== "summary" ? (
          <div className={uiStep === "setup" ? "lg:col-span-5" : ""}>
            <SetupPanel
              compactEmptyMode={uiStep === "upload"}
              mode={mode}
              onModeChange={handleModeChange}
              autoDetectedMode={autoDetectedMode}
              sessionTitle={sessionTitle}
              onSessionTitleChange={setSessionTitle}
              sessionDate={sessionDate}
              onSessionDateChange={setSessionDate}
              hasVideo={!isEmpty}
              isUploading={isUploading}
              isCalibMode={isCalibMode}
              onToggleCalib={() => setIsCalibMode((v) => !v)}
              onAutoDetect={handleAutoDetect}
              isAutoDetecting={isAutoDetecting}
              onResetStandardFrame={() => window.__resetCalibValid?.()}
              onClearCalib={() => {
                playersRef.current = [];
                window.__assignedPlayers = [];
                calibRef.current = [];
                setAssignedPlayers([]);
                updateCalibState([], false, 999.0);
                setIsCalibMode(true);
              }}
              calibPointsCount={calibPoints.length}
              reprojErrorM={reprojErrorM}
              calibStatusText={calibStatusText}
              calibStatusTone={calibStatusTone}
              assignedPlayers={assignedPlayers}
              onUpdatePlayer={(idx, patch) =>
                setAssignedPlayers((prev) => {
                  const next = prev.map((p, i) => (i === idx ? { ...p, ...patch } : p));
                  playersRef.current = next;
                  window.__assignedPlayers = next;
                  return next;
                })
              }
              onRemovePlayer={(idx) =>
                setAssignedPlayers((prev) => {
                  const next = prev.filter((_, i) => i !== idx);
                  playersRef.current = next;
                  window.__assignedPlayers = next;
                  if (!next.length) setPlayerAnchorFrame(null);
                  return next;
                })
              }
              onResetPlayersAtFrame={() => {
                playersRef.current = [];
                window.__assignedPlayers = [];
                setAssignedPlayers([]);
                setPlayerAnchorFrame(null);
                setIsCalibMode(true);
              }}
              uploadStatusText={showAnchorWarning && uploadStatusTone !== "error"
                ? ANCHOR_OUTSIDE_MESSAGE : uploadStatusText}
              uploadStatusTone={showAnchorWarning ? "error" : uploadStatusTone}
              anchorOutside={anchorOutside}
              uploadProgressPct={uploadProgressPct}
              canProcess={canProcess}
              isProcessHighlight={isProcessHighlight}
              isProcessing={isProcessing}
              onStartProcess={handleStartProcess}
              onCancelProcess={async () => {
                try {
                  await cancelAiProcess(activeJobIdRef.current);
                } catch {
                  setUploadStatusText("Chưa hủy được phân tích. Hãy thử lại.");
                }
              }}
              onGoBackUpload={() => {
                setIsEmpty(true);
                setVideoSrc("");
                setIsCalibMode(false);
              }}
            />
          </div>
        ) : null}
      </div>

      {/* Step 1 Below Dropzone: 3 Recent Matches (No Score!) */}
      {uiStep === "upload" && recentSessions.length > 0 ? (
        <div className="flex flex-col gap-3 pt-2">
          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="text-[11px] font-bold uppercase tracking-wider text-slate-500">3 TRẬN ĐẤU GẦN ĐÂY</div>
              <p className="text-xs text-slate-500">Truy cập nhanh kết quả các trận đã phân tích trước đó</p>
            </div>
            {onOpenHistory ? (
              <button
                type="button"
                onClick={onOpenHistory}
                className="text-xs font-semibold text-red-600 hover:text-red-700"
              >
                Xem tất cả lịch sử →
              </button>
            ) : null}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {recentSessions.map((rs) => {
              const rSum = rs.summary || {};
              return (
                <Card key={rs.session_id} className="p-4 flex flex-col justify-between gap-3 hover:shadow-sm transition">
                  <div className="flex flex-col gap-1.5">
                    <div className="flex items-center justify-between gap-2 text-[11px]">
                      <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-700 font-semibold">
                        {rs.mode === "singles" ? "Đánh đơn" : "Đánh đôi"}
                      </span>
                      <span className="text-slate-400">{String(rs.played_at || "").slice(0, 10)}</span>
                    </div>
                    <div className="text-sm font-bold text-slate-900 line-clamp-1">{rs.title}</div>
                    <div className="text-xs text-slate-500">
                      {rSum.shots_count || 0} chạm
                      {rSum.total_distance_m !== null && rSum.total_distance_m !== undefined
                        ? ` · ${rSum.total_distance_m} m di chuyển`
                        : ""}
                    </div>
                  </div>
                  <div className="flex items-center justify-between gap-2 pt-2 border-t border-slate-100 text-xs">
                    <span className="text-slate-500 tabular-nums">
                      {rSum.duration_sec || 0}s · {rSum.rallies_count || 0} rallies
                    </span>
                    <button
                      type="button"
                      onClick={() => onOpenSession?.(rs.session_id)}
                      className="font-semibold text-red-600 hover:text-red-700"
                    >
                      Xem số liệu →
                    </button>
                  </div>
                </Card>
              );
            })}
          </div>
        </div>
      ) : null}

      {/* Step 3 Full Analytics Dashboard */}
      {uiStep === "summary" ? (
        analytics && matchData ? (
          <div className="flex flex-col gap-5">
            {/* Row of 5 SmashLog KPIs */}
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
              <KpiCard
                label="Tổng số pha cầu"
                value={`${analytics.ralliesCount}`}
                subtext={`TB ${analytics.avgShotsPerRally} cú / pha`}
                accent="red"
                icon={<RallyExchangeIcon className="w-4 h-4" />}
              />
              <KpiCard
                label="Pha cầu dài nhất"
                value={analytics.longestRally ? `${analytics.longestRally.shotCount} cú` : "--"}
                subtext={analytics.longestRally ? `Pha #${analytics.longestRally.id} (${analytics.longestRally.durationSec}s)` : "Chưa có"}
                accent="slate"
                icon={<Trophy className="w-4 h-4" />}
              />
              <KpiCard
                label="Tổng chạm cầu"
                value={`${analytics.shotsCount}`}
                subtext={`Thời lượng ${matchData.video?.duration_sec || 0}s`}
                accent="blue"
                icon={<ShuttlecockIcon className="w-4 h-4" />}
              />
              <KpiCard
                label="Smash nhanh nhất"
                value={analytics.maxSmashKmh !== null ? `${Math.round(analytics.maxSmashKmh)} km/h` : "--"}
                subtext={`Tổng Smash: ${analytics.smashCount} cú`}
                accent="orange"
                icon={<RacketSmashIcon className="w-4 h-4" />}
              />
              <KpiCard
                label="Tổng quãng đường"
                value={analytics.totalDistanceM !== null ? `${analytics.totalDistanceM} m` : "—"}
                subtext={
                  analytics.maxPlayerSpeedMps !== null
                    ? `Chạy nhanh nhất: ${analytics.maxPlayerSpeedMps} m/s`
                    : "Tự động (không căn sân)"
                }
                accent="red"
                icon={<FootworkIcon className="w-4 h-4" />}
              />
            </div>

            <GroupACharts
              matchData={matchData}
              analytics={analytics}
              onJumpToFrame={(f) => {
                setIsCalibMode(false);
                const sf = matchData.video?.start_frame || 0;
                window.__seekToTime?.((sf + f) / (matchData.video?.fps || 30));
              }}
              onEditRally={handleEditRally}
              editable={true}
            />

            <GroupBCharts
              matchData={matchData}
              analytics={analytics}
              onJumpToFrame={(f) => {
                setIsCalibMode(false);
                const sf = matchData.video?.start_frame || 0;
                window.__seekToTime?.((sf + f) / (matchData.video?.fps || 30));
              }}
            />
          </div>
        ) : (
          <Card className="p-6 text-center text-sm text-slate-600">
            Chưa có kết quả phân tích. Hãy tải video lên ở bước <b>Tải lên</b> / <b>Thiết lập trận</b>.
          </Card>
        )
      ) : null}
    </div>
  );
}
