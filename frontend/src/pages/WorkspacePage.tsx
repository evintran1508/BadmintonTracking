import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, FileDown, Flame, Footprints, Save, SlidersHorizontal, Trophy } from "lucide-react";
import type { CalibPoint, MatchDocument } from "../types/match";
import {
  autoSetupVideo,
  cancelAiProcess,
  deleteActiveMatch,
  fetchActiveMatch,
  generateSessionPdf,
  pollAiProcessStatus,
  saveSessionMatch,
  startAiProcess,
  updateSessionEdits,
} from "../lib/api";
import { computeMatchAnalytics, PLAYER_DISTINCT_COLORS, type EndReason, type SessionEdits } from "../lib/matchAnalytics";
import { courtToPx, solveCourtCalibration } from "../lib/projection";
import { createScoreManager, type ScoreState } from "../lib/scoreManager";
import { GroupACharts } from "../components/GroupACharts";
import { GroupBCharts } from "../components/GroupBCharts";
import { SetupPanel, type AssignedPlayerDraft } from "../components/SetupPanel";
import { Card, KpiCard } from "../components/ui";
import { VideoHudStage } from "../components/VideoHudStage";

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

export function WorkspacePage({
  sessionId,
  initialTab,
  onOpenReport,
  onSessionSaved,
}: {
  sessionId: string | null;
  initialTab: string | null;
  onOpenReport: (sessionId: string) => void;
  onSessionSaved: (sessionId: string) => void;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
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
  const [maxFrames, setMaxFrames] = useState<number>(450);
  const [uploadedFps, setUploadedFps] = useState<number>(30);
  const [startFromCurrent, setStartFromCurrent] = useState<boolean>(true);
  const [currentVideoFrame, setCurrentVideoFrame] = useState<number>(0);
  const [sessionTitle, setSessionTitle] = useState<string>("");
  const [activeSessionId, setActiveSessionId] = useState<string | null>(sessionId);

  const [calibPoints, setCalibPoints] = useState<CalibPoint[]>([]);
  const [reprojErrorM, setReprojErrorM] = useState<number>(999.0);
  const [gridDrawn, setGridDrawn] = useState<boolean>(false);
  const [assignedPlayers, setAssignedPlayers] = useState<AssignedPlayerDraft[]>([]);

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
  const [processButtonLabel, setProcessButtonLabel] = useState("Bắt đầu phân tích");

  const [scoreSnapshot, setScoreSnapshot] = useState<ScoreState>(() => ({ ...scoreMgrRef.current.state }));
  const [edits, setEdits] = useState<SessionEdits>({});
  const [savingEdits, setSavingEdits] = useState(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);

  // Refs for stable window.__* test hooks (never overwritten backwards by effects)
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
        setCalibStatusText(`Điểm: ${pts.length}/6 · Sai số ${err.toFixed(2)}m (Vượt 0.25m — Chỉnh lại điểm)`);
        setCalibStatusTone("error");
      } else {
        setCalibStatusText(`Điểm: ${pts.length}/6 · Sai số chiếu: ${err.toFixed(2)}m (Hợp lệ — Sẵn sàng phân tích)`);
        setCalibStatusTone("ok");
      }
    } else {
      const labels = ["Góc Xa-Trái", "Góc Xa-Phải", "Cọc Lưới Trái", "Cọc Lưới Phải", "Góc Gần-Trái", "Góc Gần-Phải"];
      setCalibStatusText(`Điểm: ${pts.length}/6 — Chấm lên video: ${labels[pts.length] || ""}`);
      setCalibStatusTone("neutral");
    }
  }, []);

  // Load match on mount or session change
  useEffect(() => {
    let active = true;
    setActiveSessionId(sessionId);
    window.__dataDeleted = false;

    fetchActiveMatch(sessionId)
      .then((doc) => {
        if (!active) return;
        setMatchData(doc);
        if (doc.empty) {
          setIsEmpty(true);
          setVideoSrc("");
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
        setVideoMetaDim({ width: doc.video?.width || 1280, height: doc.video?.height || 720 });
        setUploadedFps(doc.video?.fps || 30);
        if ((doc.video?.start_frame || 0) > 0) {
          setPendingSeekSec((doc.video.start_frame || 0) / (doc.video?.fps || 30));
          setCurrentVideoFrame(doc.video.start_frame || 0);
        }
        if (doc.match_id?.startsWith("mock_")) {
          setVideoSrc("/mock_video.webm");
          setUploadStatusText("Đang dùng dữ liệu mẫu (MOCK=1).");
        } else if (sessionId) {
          setVideoSrc(`/api/sessions/${encodeURIComponent(sessionId)}/video`);
          setHasUploadedVideo(true);
          setUploadStatusText(`Đang mở buổi ${sessionId} (${doc.shots?.length || 0} cú chạm).`);
        } else {
          setVideoSrc("/uploaded_input.mp4");
          setHasUploadedVideo(true);
        }

          if (initialTab !== "setup" && doc.court?.calib_points?.length >= 4) {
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
          window.__assignedPlayers = pInit;
          setAssignedPlayers(pInit);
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
          setUploadStatusText(`Lỗi tải dữ liệu: ${err?.message || err}`);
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
      const next = [
        ...playersRef.current,
        { id: `p${playersRef.current.length + 1}`, name, team, px: [px, py] as [number, number] },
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
      await window.__seekToTime?.((sf + shot.frame) / (m.video?.fps || 30));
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

  const handleFileSelected = (file: File) => {
    setIsEmpty(false);
    setIsUploading(true);
    setActiveTab("setup");
    setIsProcessHighlight(false);
    setPendingSeekSec(null);
    const localBlob = URL.createObjectURL(file);
    setVideoSrc(localBlob);
    setUploadProgressPct(6);
    setUploadStatusText(`Đang tải video (${file.name})...`);
    setUploadStatusTone("neutral");

    const ext = file.name.includes(".") ? file.name.slice(file.name.lastIndexOf(".")) : ".mp4";
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/upload-video?ext=${encodeURIComponent(ext)}`);

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) {
        const pct = Math.round((ev.loaded / ev.total) * 85);
        setUploadProgressPct(pct);
        setUploadStatusText(
          pct < 85 ? `Đang tải lên (${pct}%)...` : "Đang tìm khung hình rõ sân và người chơi..."
        );
      }
    };

    xhr.onload = () => {
      setIsUploading(false);
      let data: any = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        setUploadProgressPct(null);
        setIsEmpty(true);
        setUploadStatusText("Lỗi phản hồi từ máy chủ.");
        setUploadStatusTone("error");
        return;
      }
      if (xhr.status !== 200 || !data.ok) {
        setUploadProgressPct(null);
        setIsEmpty(true);
        setUploadStatusText(`Lỗi tải video: ${data.error || xhr.status}`);
        setUploadStatusTone("error");
        return;
      }

      setUploadProgressPct(100);
      setTimeout(() => setUploadProgressPct(null), 500);
      const vidFps = data.fps || 30;
      setUploadedFps(vidFps);
      const bestFrame = Number(data.best_frame_idx || 0);
      if (data.videoUrl) setVideoSrc(data.videoUrl);
      setVideoMetaDim({ width: data.width || 1280, height: data.height || 720 });
      setPendingSeekSec(bestFrame > 0 ? bestFrame / vidFps : 0);
      setCurrentVideoFrame(bestFrame);

      if (Array.isArray(data.calib_points) && data.calib_points.length === 6) {
        const { reprojErrorM: err } = solveCourtCalibration(data.calib_points);
        calibRef.current = data.calib_points;
        updateCalibState(data.calib_points, true, err);
      } else {
        window.__resetCalibValid?.();
      }

      if (Array.isArray(data.initial_players)) {
        const nextP = data.initial_players.map((p: any) => ({
          id: p.id,
          name: p.name,
          team: p.team,
          px: p.click_px,
        }));
        playersRef.current = nextP;
        window.__assignedPlayers = nextP;
        setAssignedPlayers(nextP);
      }

      setHasUploadedVideo(true);
      setIsCalibMode(true);
      setIsProcessHighlight(true);
      const frameNote = bestFrame > 0 ? ` tại khung hình #${bestFrame}` : "";
      setUploadStatusText(
        `✓ Đã tự động canh sân (6 điểm${frameNote}) và nhận diện ${data.initial_players?.length || 0} người chơi. Kiểm tra lại các mốc rồi nhấn "Bắt đầu phân tích".`
      );
      setUploadStatusTone("ok");
    };

    xhr.onerror = () => {
      setIsUploading(false);
      setUploadProgressPct(null);
      setIsEmpty(true);
      setUploadStatusText("Lỗi kết nối máy chủ.");
      setUploadStatusTone("error");
    };

    xhr.send(file);
  };

  const handleAutoDetect = async () => {
    setIsAutoDetecting(true);
    setCalibStatusText("Đang tìm khung hình rõ sân ở giữa video...");
    setCalibStatusTone("neutral");
    try {
      const fps = matchData?.video?.fps || uploadedFps || 30;
      const curF = Math.round((videoRef.current?.currentTime || 0) * fps);
      const data = await autoSetupVideo({
        mode,
        useUploadedVideo: hasUploadedVideo,
        currentFrame: curF > 0 ? curF : undefined,
      });
      if (Array.isArray(data.calib_points) && data.calib_points.length === 6) {
        const { reprojErrorM: err } = solveCourtCalibration(data.calib_points);
        calibRef.current = data.calib_points;
        updateCalibState(data.calib_points, true, err);
      }
      if (Array.isArray(data.initial_players)) {
        const nextP = data.initial_players.map((p: any) => ({
          id: p.id,
          name: p.name,
          team: p.team,
          px: p.click_px,
        }));
        playersRef.current = nextP;
        window.__assignedPlayers = nextP;
        setAssignedPlayers(nextP);
      }
      if (data.best_frame_idx > 0) {
        setPendingSeekSec(data.best_frame_idx / fps);
        setCurrentVideoFrame(data.best_frame_idx);
      }
      setIsCalibMode(true);
      setCalibStatusText(
        `Đã tự động canh 6 điểm sân (khung ${data.best_frame_idx || 0}) và ${data.initial_players?.length || 0} người chơi.`
      );
      setCalibStatusTone("ok");
    } catch (err: any) {
      window.__resetCalibValid?.();
      setCalibStatusText(`Đã đặt khung 6 điểm chuẩn (${err?.message || err})`);
      setCalibStatusTone("neutral");
    } finally {
      setIsAutoDetecting(false);
    }
  };

  const handleStartProcess = async () => {
    setIsProcessing(true);
    setIsProcessHighlight(false);
    setProcessButtonLabel("Đang phân tích (10%)...");
    setUploadProgressPct(10);
    setUploadStatusText("Đang chuẩn bị dữ liệu phân tích...");
    setUploadStatusTone("neutral");

    try {
      const fpsNow = matchData?.video?.fps || uploadedFps || 30;
      const startFramePayload = startFromCurrent
        ? Math.max(0, Math.round((videoRef.current?.currentTime || 0) * fpsNow))
        : 0;
      await startAiProcess({
        mode,
        max_frames: maxFrames,
        start_frame: startFramePayload,
        title: sessionTitle.trim() || undefined,
        calib_points: calibPoints,
        initial_players: assignedPlayers.map((p, i) => ({
          id: p.id,
          name: p.name,
          team: p.team,
          color: PLAYER_COLORS[i % PLAYER_COLORS.length],
          click_px: p.px,
        })),
      });

      while (true) {
        await new Promise((r) => setTimeout(r, 600));
        const st = await pollAiProcessStatus();
        setUploadProgressPct(st.progress || 15);
        setProcessButtonLabel(`Đang xử lý ${st.progress || 15}%...`);
        if (st.message) setUploadStatusText(st.message);
        if (st.status === "CANCELLED") {
          setUploadStatusText("Đã hủy phân tích.");
          setUploadStatusTone("error");
          break;
        }
        if (st.status === "COMPLETED" && st.match) {
          setMatchData(st.match);
          setIsEmpty(false);
          setIsCalibMode(false);
          setActiveTab("summary");
          const sfDone = st.match.video?.start_frame || 0;
          if (sfDone > 0) {
            setPendingSeekSec(sfDone / (st.match.video?.fps || fpsNow));
          }
          if (st.session_id) setActiveSessionId(st.session_id);
          setUploadStatusText(`Hoàn tất: ${st.match.video.total_frames} khung hình · ${st.match.shots.length} cú đánh.`);
          setUploadStatusTone("ok");
          break;
        }
        if (st.status === "FAILED") {
          throw new Error(st.error || "Phân tích thất bại");
        }
      }
    } catch (err: any) {
      setUploadStatusText(`Lỗi xử lý: ${err?.message || err}`);
      setUploadStatusTone("error");
    } finally {
      setIsProcessing(false);
      setProcessButtonLabel("Bắt đầu phân tích");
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
        setSaveMessage("Đã lưu chỉnh sửa vào lịch sử buổi tập.");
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

  const handleDeleteData = async () => {
    window.__dataDeleted = true;
    await deleteActiveMatch().catch(() => {});
    setMatchData(null);
    setIsEmpty(true);
    setVideoSrc("");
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

  const canProcess = calibPoints.length >= 6 && reprojErrorM <= 0.25;

  return (
    <div className="flex flex-col gap-4">
      <VideoHudStage
        videoRef={videoRef}
        matchData={matchData}
        isEmpty={isEmpty}
        isUploading={isUploading}
        uploadProgressPct={uploadProgressPct}
        uploadStatusText={uploadStatusText}
        videoSrc={videoSrc}
        videoMetaDim={videoMetaDim}
        videoFps={uploadedFps}
        pendingSeekSec={pendingSeekSec}
        onPendingSeekApplied={() => setPendingSeekSec(null)}
        onCurrentFrameChange={(f) => setCurrentVideoFrame(f)}
        isCalibMode={isCalibMode}
        calibPoints={calibPoints}
        assignedPlayers={assignedPlayers}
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

      {/* Workspace Tabs + Quick Actions */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-xl bg-white border border-slate-200 p-1 shadow-2xs">
          <button
            id="tab-btn-setup"
            type="button"
            onClick={() => setActiveTab("setup")}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg transition ${
              activeTab === "setup" ? "bg-emerald-600 text-white" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" /> Thiết lập &amp; Calib
          </button>
          <button
            id="tab-btn-summary"
            type="button"
            onClick={() => {
              setActiveTab("summary");
              setIsCalibMode(false);
            }}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg transition ${
              activeTab === "summary" ? "bg-emerald-600 text-white" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Activity className="w-3.5 h-3.5" /> Tổng quan &amp; Thống kê
          </button>
        </div>

        {analytics ? (
          <div className="flex flex-wrap items-center gap-2">
            {saveMessage ? <span className="text-xs text-emerald-700 font-medium">{saveMessage}</span> : null}
            <button
              type="button"
              disabled={savingEdits}
              onClick={handleSaveSession}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-white hover:bg-slate-50 text-slate-800 border border-slate-200 rounded-lg"
            >
              <Save className="w-3.5 h-3.5 text-emerald-600" /> {savingEdits ? "Đang lưu..." : "Lưu vào lịch sử"}
            </button>
            <button
              type="button"
              onClick={handleExportPdf}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold bg-orange-500 hover:bg-orange-600 text-white rounded-lg"
            >
              <FileDown className="w-3.5 h-3.5" /> Xuất báo cáo PDF
            </button>
          </div>
        ) : null}
      </div>

      {activeTab === "setup" ? (
        <SetupPanel
          mode={mode}
          onModeChange={(nextMode) => {
            modeRef.current = nextMode;
            setMode(nextMode);
            const targets = getTargetCourtCoords(nextMode);
            if (calibRef.current.length > 0) {
              const updated = calibRef.current.map((p, idx) => ({ ...p, court_m: targets[idx] || p.court_m }));
              const { reprojErrorM: err } = updated.length >= 6 ? solveCourtCalibration(updated) : { reprojErrorM: 999 };
              calibRef.current = updated;
              updateCalibState(updated, updated.length >= 6, err);
            }
          }}
          maxFrames={maxFrames}
          onMaxFramesChange={setMaxFrames}
          startFromCurrent={startFromCurrent}
          onStartFromCurrentChange={setStartFromCurrent}
          currentVideoFrame={currentVideoFrame}
          sessionTitle={sessionTitle}
          onSessionTitleChange={setSessionTitle}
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
          uploadStatusText={uploadStatusText}
          uploadStatusTone={uploadStatusTone}
          uploadProgressPct={uploadProgressPct}
          canProcess={canProcess}
          isProcessHighlight={isProcessHighlight}
          isProcessing={isProcessing}
          processButtonLabel={processButtonLabel}
          onStartProcess={handleStartProcess}
          onCancelProcess={() => cancelAiProcess()}
        />
      ) : analytics && matchData ? (
        <div className="flex flex-col gap-5">
          {/* Row of 4 Hero KPIs */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <KpiCard
              label="Tỷ số & Chuỗi điểm"
              value={`${analytics.score.teamA} — ${analytics.score.teamB}`}
              subtext={`Chuỗi max: A ${analytics.streaks.maxStreakA} · B ${analytics.streaks.maxStreakB}`}
              confidence={analytics.confidence.winnerError}
              accent="blue"
              icon={<Trophy className="w-4 h-4" />}
            />
            <KpiCard
              label="Smash & Tốc độ max"
              value={analytics.maxSmashKmh !== null ? `${Math.round(analytics.maxSmashKmh)} km/h` : "Chưa đo"}
              subtext={`Tổng Smash: ${analytics.smashCount} cú`}
              confidence={analytics.confidence.shuttleSpeed}
              accent="orange"
              icon={<Flame className="w-4 h-4" />}
            />
            <KpiCard
              label="Tổng quãng đường"
              value={`${analytics.totalDistanceM} m`}
              subtext={`Chạy nhanh nhất: ${analytics.maxPlayerSpeedMps} m/s`}
              confidence={analytics.confidence.movement}
              accent="emerald"
              icon={<Footprints className="w-4 h-4" />}
            />
            <KpiCard
              label="Pha cầu dài nhất"
              value={analytics.longestRally ? `${analytics.longestRally.shotCount} cú` : "—"}
              subtext={`TB ${analytics.avgShotsPerRally} cú / pha (${analytics.ralliesCount} pha)`}
              confidence={analytics.confidence.shotTypes}
              accent="slate"
              icon={<Activity className="w-4 h-4" />}
            />
          </div>

          <section className="flex flex-col gap-3">
            <h2 className="text-base font-bold text-slate-900">Nhóm A — Thống kê trận đấu</h2>
            <GroupACharts
              analytics={analytics}
              onJumpToFrame={(f) => {
                setIsCalibMode(false);
                const sf = matchData.video?.start_frame || 0;
                window.__seekToTime?.((sf + f) / (matchData.video?.fps || 30));
              }}
              onEditRally={handleEditRally}
              editable={true}
            />
          </section>

          <section className="flex flex-col gap-3">
            <h2 className="text-base font-bold text-slate-900">Nhóm B — Di chuyển, Điểm rơi &amp; Lối chơi</h2>
            <GroupBCharts
              matchData={matchData}
              analytics={analytics}
              onJumpToShot={(idx) => window.__jumpToShot?.(idx)}
              onJumpToFrame={(f) => {
                setIsCalibMode(false);
                const sf = matchData.video?.start_frame || 0;
                window.__seekToTime?.((sf + f) / (matchData.video?.fps || 30));
              }}
              onDeleteData={handleDeleteData}
            />
          </section>
        </div>
      ) : (
        <Card className="p-6 text-center text-sm text-slate-600">
          Chưa có kết quả phân tích. Hãy tải video lên ở tab <b>Thiết lập &amp; Calib</b>.
        </Card>
      )}
    </div>
  );
}
