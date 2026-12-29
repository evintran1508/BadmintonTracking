import type { MatchDocument } from "../types/match";
import {
  samplePlayerAtTime,
  sampleShuttleAtTime,
  sampleShuttleRibbon,
} from "./hudInterpolator";
import { buildPlayerColorMap } from "./matchAnalytics";
import { courtToPx } from "./projection";
import type { ScoreState } from "./scoreManager";

export interface HudLayerState {
  topBar: boolean;
  footRings: boolean;
  playerTags: boolean;
  lockOn: boolean;
  poseSkeleton: boolean;
  moveTable: boolean;
  courtMap: boolean;
}

export interface HudRenderStats {
  frameIdx: number;
  t: number;
  drawn: {
    rallyTime: boolean;
    rallyCount: boolean;
    shotSpeed: boolean;
    shuttleSpeed: boolean;
    shotType: boolean;
    shotNo: boolean;
    scoreBoard: boolean;
    lockOn: boolean;
    playerTags: boolean;
    footRings: boolean;
    poseSkeleton: boolean;
    moveTable: boolean;
    distCalories: boolean;
    courtMap: boolean;
    smashEffect: boolean;
  };
}

export function drawRoundedPanel(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
  fill?: string,
  stroke?: string,
  lineW = 1
) {
  ctx.beginPath();
  if (ctx.roundRect) {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineW;
    ctx.stroke();
  }
}

const SHOT_META: Record<string, { label: string; color: string; glow: [number, number, number]; core: string }> = {
  Smash: { label: "SMASH", color: "#F97316", glow: [249, 115, 22], core: "#FEF08A" },
  Net: { label: "NET", color: "#38BDF8", glow: [56, 189, 248], core: "#E0F2FE" },
  Drop: { label: "DROP", color: "#67E8F9", glow: [56, 189, 248], core: "#E0F2FE" },
  Drive: { label: "DRIVE", color: "#FACC15", glow: [250, 204, 21], core: "#FEF9C3" },
  Clear: { label: "CLEAR", color: "#34D399", glow: [250, 204, 21], core: "#FEF9C3" },
  Lift: { label: "LIFT", color: "#2DD4BF", glow: [45, 212, 191], core: "#CCFBF1" },
  Serve: { label: "SERVE", color: "#FDE047", glow: [250, 204, 21], core: "#FEF9C3" },
};

// 13-joint compact pose topology: [0:nose, 1:Lsh, 2:Rsh, 3:Lel, 4:Rel, 5:Lwr, 6:Rwr, 7:Lhp, 8:Rhp, 9:Lkn, 10:Rkn, 11:Lak, 12:Rak]
const POSE_BONES: ReadonlyArray<[number, number]> = [
  [1, 2],
  [1, 3],
  [3, 5],
  [2, 4],
  [4, 6],
  [7, 8],
  [7, 9],
  [9, 11],
  [8, 10],
  [10, 12],
];

function parseHexRgb(hex: string): [number, number, number] {
  const clean = hex.trim().replace("#", "");
  if (clean.length === 3) {
    return [
      parseInt(clean[0] + clean[0], 16) || 56,
      parseInt(clean[1] + clean[1], 16) || 189,
      parseInt(clean[2] + clean[2], 16) || 248,
    ];
  }
  if (clean.length >= 6) {
    return [
      parseInt(clean.slice(0, 2), 16) || 56,
      parseInt(clean.slice(2, 4), 16) || 189,
      parseInt(clean.slice(4, 6), 16) || 248,
    ];
  }
  return [56, 189, 248];
}

function liftNeonRgb(hex: string): [number, number, number] {
  const [cr, cg, cb] = parseHexRgb(hex);
  return [
    Math.min(255, Math.round(cr * 0.78 + 56)),
    Math.min(255, Math.round(cg * 0.78 + 56)),
    Math.min(255, Math.round(cb * 0.78 + 56)),
  ];
}

function projectImgToCourtPx(H: number[], xPx: number, yPx: number): [number, number] | null {
  if (!H || H.length !== 9) return null;
  const w = H[6] * xPx + H[7] * yPx + H[8];
  if (Math.abs(w) < 1e-6) return null;
  return [(H[0] * xPx + H[1] * yPx + H[2]) / w, (H[3] * xPx + H[4] * yPx + H[5]) / w];
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function drawEllipticalArcStroke(
  ctx: CanvasRenderingContext2D,
  rx: number,
  ry: number,
  a0: number,
  a1: number,
  lineW: number,
  strokeStyle: string | CanvasGradient
) {
  ctx.beginPath();
  ctx.ellipse(0, 0, rx, ry, 0, a0, a1);
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineW;
  ctx.stroke();
}

export function renderOutOfRangeHud(
  ctx: CanvasRenderingContext2D,
  matchData: MatchDocument,
  videoFrameIdx: number,
  layerState: Partial<HudLayerState>,
  scoreState: ScoreState | null,
  canvasW: number,
  canvasH: number
): void {
  const cw = canvasW;
  const ch = canvasH;
  const u = Math.max(0.82, Math.min(cw / 854, ch / 480));
  void scoreState;
  ctx.clearRect(0, 0, cw, ch);

  const startFrame = matchData.video?.start_frame || 0;
  const endFrame = startFrame + Math.max(0, (matchData.frames?.length || 1) - 1);
  const fps = matchData.video?.fps || 30;
  const isCalibrated =
    matchData.court?.calibrated !== false && Boolean(matchData.court?.homography_img_to_court);

  if (layerState.topBar !== false) {
    const fmt = (sec: number) => {
      const m = Math.floor(sec / 60);
      const s = Math.floor(sec % 60);
      return `${m}:${String(s).padStart(2, "0")}`;
    };
    const msg = `Ngoài đoạn đã phân tích (${fmt(startFrame / fps)} – ${fmt(endFrame / fps)})`;
    ctx.save();
    ctx.font = `600 ${Math.round(10 * u)}px "Be Vietnam Pro", sans-serif`;
    const mw = Math.min(cw - 24, ctx.measureText(msg).width + 24 * u);
    const mx = Math.round((cw - mw) / 2);
    const my = Math.round(12 * u);
    drawRoundedPanel(
      ctx,
      mx,
      my,
      mw,
      Math.round(24 * u),
      12 * u,
      "rgba(2, 6, 23, 0.72)",
      "rgba(250, 204, 21, 0.55)",
      1.1
    );
    ctx.fillStyle = "#FEF08A";
    ctx.fillText(msg, mx + 12 * u, my + 16 * u);
    ctx.restore();
  }

  if (layerState.courtMap !== false && isCalibrated && videoFrameIdx >= 0) {
    const isMobileStage = cw <= 420 && ch >= 750;
    const bottomPad = isMobileStage ? 132 : Math.round(72 * u);
    const mapPanelW = Math.round(78 * u);
    const mapPanelH = Math.round(134 * u);
    const mapPanelX = cw - Math.round(12 * u) - mapPanelW;
    const mapPanelY = ch - bottomPad - mapPanelH;
    ctx.save();
    drawRoundedPanel(
      ctx,
      mapPanelX,
      mapPanelY,
      mapPanelW,
      mapPanelH,
      10 * u,
      "rgba(2, 6, 23, 0.60)",
      "rgba(255, 255, 255, 0.16)",
      1
    );
    ctx.fillStyle = "#CBD5E1";
    ctx.font = `600 ${Math.round(7.5 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.fillText("SÂN 2D", mapPanelX + 8 * u, mapPanelY + 12 * u);
    const cPad = Math.round(7 * u);
    const cX = mapPanelX + cPad;
    const cY = mapPanelY + Math.round(18 * u);
    const cW = mapPanelW - cPad * 2;
    const cH = mapPanelH - Math.round(25 * u);
    ctx.fillStyle = "rgba(6, 78, 59, 0.52)";
    ctx.fillRect(cX, cY, cW, cH);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
    ctx.strokeRect(cX, cY, cW, cH);
    const netY = cY + cH * 0.5;
    ctx.beginPath();
    ctx.moveTo(cX, netY);
    ctx.lineTo(cX + cW, netY);
    ctx.stroke();
    ctx.restore();
  }
}

interface SmoothedTagState {
  x: number;
  y: number;
  tSec: number;
  frame: number;
}

const playerTagStates = new WeakMap<MatchDocument, Map<string, SmoothedTagState>>();

function drawTaperedRibbon(
  ctx: CanvasRenderingContext2D,
  pts: Array<{ x: number; y: number; t: number }>,
  sx: number,
  sy: number,
  u: number,
  halfWidthMax: number,
  rgb: [number, number, number],
  coreHex: string
) {
  if (pts.length < 2) return;
  const leftSide: Array<[number, number]> = [];
  const rightSide: Array<[number, number]> = [];

  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const prev = pts[Math.max(0, i - 1)];
    const next = pts[Math.min(pts.length - 1, i + 1)];
    const dx = (next.x - prev.x) * sx;
    const dy = (next.y - prev.y) * sy;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const hw = (0.4 + halfWidthMax * Math.pow(p.t, 1.5)) * u;
    const px = p.x * sx;
    const py = p.y * sy;
    leftSide.push([px + nx * hw, py + ny * hw]);
    rightSide.push([px - nx * hw, py - ny * hw]);
  }

  const tail = pts[0];
  const head = pts[pts.length - 1];
  const [r, g, b] = rgb;

  const tracePoly = () => {
    ctx.beginPath();
    ctx.moveTo(leftSide[0][0], leftSide[0][1]);
    for (let i = 1; i < leftSide.length; i++) ctx.lineTo(leftSide[i][0], leftSide[i][1]);
    for (let i = rightSide.length - 1; i >= 0; i--) ctx.lineTo(rightSide[i][0], rightSide[i][1]);
    ctx.closePath();
  };

  // Pass 1: additive outer plasma glow
  ctx.save();
  try {
    ctx.globalCompositeOperation = "lighter";
  } catch {}
  const outerGrad = ctx.createLinearGradient(tail.x * sx, tail.y * sy, head.x * sx, head.y * sy);
  outerGrad.addColorStop(0.0, `rgba(${r}, ${g}, ${b}, 0.0)`);
  outerGrad.addColorStop(0.45, `rgba(${r}, ${g}, ${b}, 0.28)`);
  outerGrad.addColorStop(0.85, `rgba(${r}, ${g}, ${b}, 0.62)`);
  outerGrad.addColorStop(1.0, `rgba(${r}, ${g}, ${b}, 0.88)`);
  tracePoly();
  ctx.fillStyle = outerGrad;
  ctx.fill();
  ctx.restore();

  // Pass 2: crisp inner white-hot silk core
  ctx.save();
  const coreGrad = ctx.createLinearGradient(tail.x * sx, tail.y * sy, head.x * sx, head.y * sy);
  coreGrad.addColorStop(0.0, `rgba(${r}, ${g}, ${b}, 0.0)`);
  coreGrad.addColorStop(0.55, `rgba(${r}, ${g}, ${b}, 0.55)`);
  coreGrad.addColorStop(1.0, coreHex);
  ctx.strokeStyle = coreGrad;
  ctx.lineWidth = Math.max(1.2, 2.3 * u);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(pts[0].x * sx, pts[0].y * sy);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x * sx, pts[i].y * sy);
  ctx.stroke();
  ctx.restore();
}

export function renderHudFrame(
  ctx: CanvasRenderingContext2D,
  matchData: MatchDocument,
  frameIdx: number,
  layerState: Partial<HudLayerState>,
  scoreState: ScoreState | null,
  canvasW: number,
  canvasH: number,
  forExport = false,
  animTimeSec?: number,
  exactFrameIdx?: number
): HudRenderStats | null {
  if (!matchData || !matchData.frames?.length) return null;
  const total = matchData.frames.length;
  const idx = Math.max(0, Math.min(total - 1, frameIdx));
  const fExact =
    exactFrameIdx !== undefined && Number.isFinite(exactFrameIdx)
      ? Math.max(0, Math.min(total - 1, exactFrameIdx))
      : idx;
  const frame = matchData.frames[idx];
  const fps = matchData.video?.fps || 30.0;
  const tSec = animTimeSec !== undefined && !forExport ? animTimeSec : fExact / Math.max(1, fps);

  const cw = canvasW;
  const ch = canvasH;
  const vw = matchData.video?.width || 1280;
  const vh = matchData.video?.height || 720;
  const sx = cw / vw;
  const sy = ch / vh;
  const u = Math.max(0.82, Math.min(cw / 854, ch / 480));
  const isCalibrated =
    matchData.court?.calibrated !== false && Boolean(matchData.court?.homography_img_to_court);

  ctx.clearRect(0, 0, cw, ch);
  void scoreState;

  const drawn: HudRenderStats["drawn"] = {
    rallyTime: false,
    rallyCount: false,
    shotSpeed: false,
    shuttleSpeed: false,
    shotType: false,
    shotNo: false,
    scoreBoard: false,
    lockOn: false,
    playerTags: false,
    footRings: false,
    poseSkeleton: false,
    moveTable: false,
    distCalories: false,
    courtMap: false,
    smashEffect: false,
  };

  const GLASS_BG = "rgba(2, 6, 23, 0.72)";
  const GLASS_BORDER = "rgba(255, 255, 255, 0.16)";
  const TEXT_MAIN = "#F8FAFC";
  const TEXT_MUTED = "#CBD5E1";

  const playerColorMap = buildPlayerColorMap(matchData.players || []);
  const playerMap = Object.fromEntries(
    (matchData.players || []).map((p) => [p.id, { ...p, color: playerColorMap[p.id] || p.color }])
  );
  const activeRally = (matchData.rallies || []).find((r) => idx >= r.start_frame && idx <= r.end_frame);
  const pastShots = (matchData.shots || []).filter((s) => s.frame <= fExact + 0.05);
  const lastShot = frame.court_visible === false ? undefined : pastShots.at(-1);
  const lastShotAgeSec = lastShot ? (fExact - lastShot.frame) / Math.max(1, fps) : 999;
  const isRecentShot = Boolean(lastShot && lastShotAgeSec >= -0.05 && lastShotAgeSec <= 0.95);
  const isSmashActive = Boolean(
    lastShot && lastShot.shot_type === "Smash" && lastShotAgeSec >= -0.02 && lastShotAgeSec <= 1.15
  );
  const activeShotMeta = lastShot?.shot_type ? SHOT_META[lastShot.shot_type] : undefined;

  const sampledPlayers = (matchData.players || []).map((p) => ({
    player: p,
    color: playerColorMap[p.id] || p.color || "#34D399",
    sample: samplePlayerAtTime(matchData.frames, p.id, fExact),
  }));

  // 1. 3D-GROUNDED PERSPECTIVE FOOT RINGS (WORKS WITH OR WITHOUT COURT CALIBRATION)
  if (layerState.footRings !== false && frame.court_visible !== false) {
    const H = isCalibrated ? matchData.court.homography_img_to_court : null;
    for (const { player: p, color: pColor, sample } of sampledPlayers) {
      if (!sample?.footPx || (!sample.bboxPx && !sample.footCourtM)) continue;

      let cx = sample.footPx[0] * sx;
      let cy = sample.footPx[1] * sy;
      let ankleSpanPx = 0;
      const lAnk = sample.posePx?.[11];
      const rAnk = sample.posePx?.[12];
      if (lAnk && rAnk) {
        const midX = ((lAnk[0] + rAnk[0]) * 0.5) * sx;
        const midY = ((lAnk[1] + rAnk[1]) * 0.5) * sy;
        cx = cx * 0.45 + midX * 0.55;
        cy = cy * 0.45 + midY * 0.55;
        ankleSpanPx = Math.abs(rAnk[0] - lAnk[0]) * sx;
      }

      const bhCanvas = sample.bboxPx ? Math.max(36 * u, (sample.bboxPx[3] - sample.bboxPx[1]) * sy) : 110 * u;
      let rx = clamp(Math.max(bhCanvas * 0.25, ankleSpanPx * 0.58 + 12 * u), 16 * u, 64 * u);
      let aspect = 0.26 + 0.17 * clamp(cy / Math.max(1, ch), 0, 1);

      // Refine perspective squash ratio from Homography Jacobian when calibrated
      if (H && H.length === 9 && sample.footPx) {
        const [fx, fy] = sample.footPx;
        const hw = H[6] * fx + H[7] * fy + H[8];
        if (Math.abs(hw) > 1e-6) {
          const cxM = (H[0] * fx + H[1] * fy + H[2]) / hw;
          const cyM = (H[3] * fx + H[4] * fy + H[5]) / hw;
          const p0 = courtToPx(H, cxM, cyM);
          const pR = courtToPx(H, cxM + 0.4, cyM);
          const pD = courtToPx(H, cxM, cyM + 0.4);
          if (Number.isFinite(p0[0]) && Number.isFinite(pR[0]) && Number.isFinite(pD[0])) {
            const lenR = Math.hypot((pR[0] - p0[0]) * sx, (pR[1] - p0[1]) * sy);
            const lenD = Math.hypot((pD[0] - p0[0]) * sx, (pD[1] - p0[1]) * sy);
            if (lenR > 2) {
              aspect = clamp(lenD / lenR, 0.24, 0.50);
              rx = clamp(Math.max(lenR * 1.12, ankleSpanPx * 0.54 + 10 * u), 16 * u, 64 * u);
            }
          }
        }
      }
      const ry = Math.max(6 * u, rx * aspect);

      const isHitterRecent = Boolean(isRecentShot && lastShot?.player_id === p.id);
      const isStrikePulse = Boolean(lastShot?.player_id === p.id && lastShotAgeSec >= 0 && lastShotAgeSec <= 0.42);
      const accentHex = isHitterRecent ? (activeShotMeta?.color || "#FACC15") : pColor;
      const [nr, ng, nb] = liftNeonRgb(accentHex);
      const pulse = 0.88 + 0.12 * Math.sin(tSec * (isHitterRecent ? 8.0 : 3.4));
      const spin = tSec * (isHitterRecent ? 3.8 : 2.1);

      ctx.save();
      ctx.translate(cx, cy);

      // 1) Ground contact shadow
      ctx.save();
      ctx.scale(1, aspect);
      const shGrad = ctx.createRadialGradient(0, 0, rx * 0.12, 0, 0, rx * 1.15);
      shGrad.addColorStop(0.0, "rgba(2, 6, 23, 0.36)");
      shGrad.addColorStop(0.72, "rgba(2, 6, 23, 0.18)");
      shGrad.addColorStop(1.0, "rgba(2, 6, 23, 0.0)");
      ctx.fillStyle = shGrad;
      ctx.beginPath();
      ctx.arc(0, 0, rx * 1.15, 0, Math.PI * 2);
      ctx.fill();

      // 2) Pulsing floor holographic bloom
      const bloomGrad = ctx.createRadialGradient(0, 0, rx * 0.55, 0, 0, rx * 1.48);
      bloomGrad.addColorStop(0.0, `rgba(${nr}, ${ng}, ${nb}, 0.0)`);
      bloomGrad.addColorStop(0.45, `rgba(${nr}, ${ng}, ${nb}, ${((isHitterRecent ? 0.36 : 0.22) * pulse).toFixed(3)})`);
      bloomGrad.addColorStop(1.0, `rgba(${nr}, ${ng}, ${nb}, 0.0)`);
      ctx.fillStyle = bloomGrad;
      ctx.beginPath();
      ctx.arc(0, 0, rx * 1.48, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // 3) Rear arc (PI .. 2*PI) dimmed for true 3D depth behind shoes/ankles
      ctx.save();
      ctx.globalAlpha = 0.34;
      drawEllipticalArcStroke(ctx, rx, ry, Math.PI, Math.PI * 2, Math.max(1.8, 2.8 * u), `rgba(${nr}, ${ng}, ${nb}, 0.92)`);
      drawEllipticalArcStroke(ctx, rx * 0.80, ry * 0.80, Math.PI, Math.PI * 2, Math.max(0.8, 1.0 * u), "rgba(255,255,255,0.45)");
      ctx.restore();

      // 4) Front arc (0 .. PI) sharp bright neon ring + white-hot specular energy sweep
      ctx.save();
      let frontStyle: string | CanvasGradient = `rgba(${nr}, ${ng}, ${nb}, 0.95)`;
      if (typeof ctx.createConicGradient === "function") {
        ctx.scale(1, aspect);
        const cg = ctx.createConicGradient(spin, 0, 0);
        cg.addColorStop(0.0, `rgba(${nr}, ${ng}, ${nb}, 0.55)`);
        cg.addColorStop(0.22, `rgba(${nr}, ${ng}, ${nb}, 0.95)`);
        cg.addColorStop(0.30, "rgba(255, 255, 255, 0.98)");
        cg.addColorStop(0.38, `rgba(${nr}, ${ng}, ${nb}, 0.95)`);
        cg.addColorStop(0.72, `rgba(${nr}, ${ng}, ${nb}, 0.65)`);
        cg.addColorStop(0.82, "rgba(255, 255, 255, 0.96)");
        cg.addColorStop(0.90, `rgba(${nr}, ${ng}, ${nb}, 0.92)`);
        cg.addColorStop(1.0, `rgba(${nr}, ${ng}, ${nb}, 0.55)`);
        ctx.beginPath();
        ctx.arc(0, 0, rx, 0, Math.PI);
        ctx.strokeStyle = cg;
        ctx.lineWidth = Math.max(2.6, (isHitterRecent ? 4.4 : 3.5) * u);
        ctx.stroke();

        // Crisp inner glass rim (front)
        ctx.beginPath();
        ctx.arc(0, 0, rx * 0.80, 0, Math.PI);
        ctx.strokeStyle = "rgba(255, 255, 255, 0.52)";
        ctx.lineWidth = Math.max(0.9, 1.2 * u);
        ctx.stroke();

        // Sleek counter-rotating tactical outer arcs
        const outerSpin = -spin * 1.15;
        ctx.lineWidth = Math.max(1.2, 1.8 * u);
        ctx.strokeStyle = `rgba(${nr}, ${ng}, ${nb}, 0.78)`;
        for (const off of [0, Math.PI]) {
          ctx.beginPath();
          ctx.arc(0, 0, rx * 1.18, outerSpin + off, outerSpin + off + Math.PI * 0.34);
          ctx.stroke();
        }
      } else {
        drawEllipticalArcStroke(ctx, rx, ry, 0, Math.PI, Math.max(2.4, 3.2 * u), frontStyle);
        drawEllipticalArcStroke(ctx, rx * 0.80, ry * 0.80, 0, Math.PI, Math.max(0.9, 1.1 * u), "rgba(255,255,255,0.48)");
      }
      ctx.restore();

      // 5) EA-FC style directional velocity chevron when moving briskly
      if (sample.speedPx > 2.2) {
        const ang = Math.atan2(sample.vyPx * sy, sample.vxPx * sx);
        const ax = Math.cos(ang) * (rx * 1.32);
        const ay = Math.sin(ang) * (ry * 1.32);
        ctx.save();
        ctx.translate(ax, ay);
        ctx.rotate(ang);
        ctx.beginPath();
        ctx.moveTo(5.5 * u, 0);
        ctx.lineTo(-3.2 * u, -4.0 * u);
        ctx.lineTo(-1.2 * u, 0);
        ctx.lineTo(-3.2 * u, 4.0 * u);
        ctx.closePath();
        ctx.fillStyle = "#FFFFFF";
        ctx.strokeStyle = `rgba(${nr}, ${ng}, ${nb}, 0.95)`;
        ctx.lineWidth = 1.2 * u;
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      // 6) Expanding racket-contact floor shockwave
      if (isStrikePulse && lastShot) {
        const prog = clamp(lastShotAgeSec / 0.42, 0, 1);
        const ease = 1 - Math.pow(1 - prog, 3);
        const [sr, sg, sb] = activeShotMeta?.glow || [250, 204, 21];
        const waveScale = 1.0 + 0.95 * ease;
        ctx.save();
        ctx.globalAlpha = 1 - prog;
        drawEllipticalArcStroke(
          ctx,
          rx * waveScale,
          ry * waveScale,
          0,
          Math.PI * 2,
          Math.max(1.2, (3.6 - 2.2 * prog) * u),
          `rgb(${sr}, ${sg}, ${sb})`
        );
        ctx.restore();
      }

      ctx.restore();
      drawn.footRings = true;
    }
  }

  // 2. TOGGLEABLE AR POSE SKELETON + AUTOMATIC RACKET-ARM KINETIC SWING ARC
  if (frame.court_visible !== false) {
    for (const { player: p, color: pColor, sample } of sampledPlayers) {
      if (!sample?.posePx) continue;
      const pose = sample.posePx;
      const validJoints = pose.filter(Boolean).length;
      const [nr, ng, nb] = liftNeonRgb(pColor);

      if (layerState.poseSkeleton && validJoints >= 4) {
        ctx.save();
        const traceSkeleton = () => {
          ctx.beginPath();
          for (const [a, b] of POSE_BONES) {
            const ja = pose[a];
            const jb = pose[b];
            if (!ja || !jb) continue;
            ctx.moveTo(ja[0] * sx, ja[1] * sy);
            ctx.lineTo(jb[0] * sx, jb[1] * sy);
          }
          const lSh = pose[1];
          const rSh = pose[2];
          const lHp = pose[7];
          const rHp = pose[8];
          const nose = pose[0];
          if (lSh && rSh && lHp && rHp) {
            const shMx = (lSh[0] + rSh[0]) * 0.5;
            const shMy = (lSh[1] + rSh[1]) * 0.5;
            const hpMx = (lHp[0] + rHp[0]) * 0.5;
            const hpMy = (lHp[1] + rHp[1]) * 0.5;
            ctx.moveTo(shMx * sx, shMy * sy);
            ctx.lineTo(hpMx * sx, hpMy * sy);
            if (nose) {
              ctx.moveTo(nose[0] * sx, nose[1] * sy);
              ctx.lineTo(shMx * sx, shMy * sy);
            }
          }
        };

        try {
          ctx.globalCompositeOperation = "lighter";
        } catch {}
        ctx.lineCap = "round";
        ctx.strokeStyle = `rgba(${nr}, ${ng}, ${nb}, 0.42)`;
        ctx.lineWidth = Math.max(3.6, 5.2 * u);
        traceSkeleton();
        ctx.stroke();

        ctx.globalCompositeOperation = "source-over";
        ctx.strokeStyle = `rgba(${Math.min(255, nr + 90)}, ${Math.min(255, ng + 90)}, ${Math.min(255, nb + 90)}, 0.92)`;
        ctx.lineWidth = Math.max(1.4, 2.0 * u);
        traceSkeleton();
        ctx.stroke();

        for (const joint of pose) {
          if (!joint) continue;
          ctx.beginPath();
          ctx.arc(joint[0] * sx, joint[1] * sy, Math.max(1.8, 2.5 * u), 0, Math.PI * 2);
          ctx.fillStyle = "#FFFFFF";
          ctx.strokeStyle = `rgb(${nr}, ${ng}, ${nb})`;
          ctx.lineWidth = 1.1 * u;
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();
        drawn.poseSkeleton = true;
      }

      // Brief glowing kinetic racket-arm swing arc on active strike (always shown even if full skeleton is off)
      if (lastShot?.player_id === p.id && lastShotAgeSec >= -0.06 && lastShotAgeSec <= 0.24) {
        const contactPt = lastShot.contact_px || null;
        const shSample = sampleShuttleAtTime(matchData.frames, lastShot.frame);
        const refX = contactPt ? contactPt[0] : (shSample?.x ?? 0);
        const refY = contactPt ? contactPt[1] : (shSample?.y ?? 0);
        const wl = pose[5];
        const wr = pose[6];
        let wristIdx: 5 | 6 = 6;
        if (wl && wr) {
          const dl = Math.hypot(wl[0] - refX, wl[1] - refY);
          const dr = Math.hypot(wr[0] - refX, wr[1] - refY);
          wristIdx = dl < dr ? 5 : 6;
        } else if (wl && !wr) {
          wristIdx = 5;
        }
        const arcPts: Array<{ x: number; y: number; t: number }> = [];
        const steps = 6;
        for (let k = steps; k >= 0; k--) {
          const sp = samplePlayerAtTime(matchData.frames, p.id, Math.max(0, fExact - k * 0.55));
          const wpt = sp?.posePx?.[wristIdx];
          if (wpt) arcPts.push({ x: wpt[0], y: wpt[1], t: (steps - k) / steps });
        }
        if (arcPts.length >= 2) {
          const [sr, sg, sb] = activeShotMeta?.glow || [250, 204, 21];
          drawTaperedRibbon(ctx, arcPts, sx, sy, u, 3.8, [sr, sg, sb], activeShotMeta?.core || "#FEF9C3");
        }
      }
    }
  }

  // 3. SHUTTLECOCK SILKY CATMULL-ROM RIBBON, MICRO-LOCK RETICLE & IMPACT SHOCKWAVE
  if (layerState.lockOn !== false && frame.court_visible !== false) {
    const shSample = sampleShuttleAtTime(matchData.frames, fExact);
    if (shSample?.visible) {
      const ribbonRgb: [number, number, number] = isSmashActive
        ? [249, 115, 22]
        : activeShotMeta?.glow || [250, 204, 21];
      const ribbonCore = isSmashActive ? "#FEF08A" : (activeShotMeta?.core || "#FEF9C3");
      const ribbon = sampleShuttleRibbon(matchData.frames, fExact, isSmashActive ? 16 : 13, 5);
      if (ribbon.length >= 2) {
        drawTaperedRibbon(ctx, ribbon, sx, sy, u, isSmashActive ? 6.2 : 4.8, ribbonRgb, ribbonCore);
      }

      // Open-center micro-lock reticle (keeps the real shuttlecock clearly visible inside)
      const bx = shSample.x * sx;
      const by = shSample.y * sy;
      const r = Math.round(9.5 * u);
      const [rr, rg, rb] = ribbonRgb;

      ctx.save();
      ctx.translate(bx, by);
      const halo = ctx.createRadialGradient(0, 0, r * 0.45, 0, 0, r * 1.9);
      halo.addColorStop(0.0, `rgba(${rr}, ${rg}, ${rb}, 0.0)`);
      halo.addColorStop(0.55, `rgba(${rr}, ${rg}, ${rb}, 0.30)`);
      halo.addColorStop(1.0, `rgba(${rr}, ${rg}, ${rb}, 0.0)`);
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(0, 0, r * 1.9, 0, Math.PI * 2);
      ctx.fill();

      ctx.rotate(tSec * 1.8);
      ctx.strokeStyle = ribbonCore;
      ctx.lineWidth = Math.max(1.2, 1.6 * u);
      const br = r * 1.05;
      const arm = 3.8 * u;
      for (let q = 0; q < 4; q++) {
        ctx.rotate(Math.PI * 0.5);
        ctx.beginPath();
        ctx.moveTo(br - arm, -br);
        ctx.lineTo(br, -br);
        ctx.lineTo(br, -br + arm);
        ctx.stroke();
      }
      ctx.restore();
      drawn.lockOn = true;
    }

    // Anisotropic racket-impact shockwave + Smash radial micro-sparks
    if (lastShot && lastShotAgeSec >= 0 && lastShotAgeSec <= 0.36) {
      const hitPt = lastShot.contact_px || (() => {
        const sf = matchData.frames[lastShot.frame]?.shuttle;
        return sf?.x_px != null && sf?.y_px != null ? ([sf.x_px, sf.y_px] as [number, number]) : null;
      })();
      if (hitPt) {
        const prog = clamp(lastShotAgeSec / 0.36, 0, 1);
        const ease = 1 - Math.pow(1 - prog, 3);
        const outSample = sampleShuttleAtTime(matchData.frames, Math.min(total - 1, lastShot.frame + 1.5));
        const tilt =
          outSample && Math.hypot(outSample.vx, outSample.vy) > 0.5
            ? Math.atan2(outSample.vy * sy, outSample.vx * sx)
            : 0;
        const [sr, sg, sb] = activeShotMeta?.glow || [250, 204, 21];

        ctx.save();
        ctx.translate(hitPt[0] * sx, hitPt[1] * sy);
        ctx.rotate(tilt);
        ctx.globalAlpha = 1 - prog;
        ctx.beginPath();
        ctx.ellipse(0, 0, (4 + 14 * ease) * u, (8 + 26 * ease) * u, 0, 0, Math.PI * 2);
        ctx.strokeStyle = `rgb(${sr}, ${sg}, ${sb})`;
        ctx.lineWidth = Math.max(1.2, (3.0 - 2.0 * prog) * u);
        ctx.stroke();

        if (lastShot.shot_type === "Smash") {
          for (let k = 0; k < 8; k++) {
            const ang = (k * Math.PI) / 4 + 0.2;
            const d0 = (4 + 22 * ease) * u;
            const d1 = d0 + (7 - 4 * prog) * u;
            ctx.beginPath();
            ctx.moveTo(Math.cos(ang) * d0, Math.sin(ang) * d0);
            ctx.lineTo(Math.cos(ang) * d1, Math.sin(ang) * d1);
            ctx.strokeStyle = k % 2 === 0 ? "#FEF08A" : "#F97316";
            ctx.lineWidth = Math.max(1.1, 1.8 * u);
            ctx.stroke();
          }
        }
        ctx.restore();
      }
    }
  }

  // 4. SPRING-DAMPED FLOATING PLAYER DIAMOND INDICATORS & SHOT CALLOUT CHIPS
  if (layerState.playerTags !== false) {
    let tags = playerTagStates.get(matchData);
    if (!tags) {
      tags = new Map();
      playerTagStates.set(matchData, tags);
    }
    ctx.save();
    const placedLabels: { x: number; y: number; width: number }[] = [];
    for (const { player: p, color: pColor, sample } of sampledPlayers) {
      if (!sample?.bboxPx && !sample?.posePx?.[0]) continue;
      const box = sample.bboxPx;
      const headNose = sample.posePx?.[0];
      const rawHeadX = headNose ? headNose[0] : (box ? (box[0] + box[2]) * 0.5 : 0);
      const rawHeadY = box ? box[1] : (headNose ? headNose[1] - 18 : 0);

      const prev = tags.get(p.id);
      const dt = prev ? tSec - prev.tSec : 0;
      const isContinuous = Boolean(
        prev && !forExport && dt > 0 && dt < 0.25 && Math.abs(fExact - prev.frame) <= 4
      );
      const k = isContinuous ? 1 - Math.exp(-Math.max(0.001, dt) * 14) : 1;
      const x = prev && isContinuous ? prev.x + (rawHeadX - prev.x) * k : rawHeadX;
      const y = prev && isContinuous ? prev.y + (rawHeadY - prev.y) * k : rawHeadY;
      tags.set(p.id, { x, y, tSec, frame: fExact });

      const active = isRecentShot && lastShot?.player_id === p.id;
      const diamondH = 7 * u;
      const diamondHalf = 5 * u;
      const labelH = 16 * u;
      const tipX = clamp(x * sx, diamondHalf + 2, cw - diamondHalf - 2);
      const tipY = clamp(y * sy - 4 * u, labelH + diamondH + 4, ch - 4);
      const arrowY = tipY - diamondH;

      ctx.font = `700 ${Math.max(9, Math.round(10 * u))}px "Be Vietnam Pro", sans-serif`;
      const labelW = Math.min(cw - 8, Math.max(28 * u, ctx.measureText(p.name).width + 14 * u));
      const labelY = arrowY - labelH;
      const gap = 3 * u;
      const preferredX = clamp(tipX - labelW / 2, 4, cw - labelW - 4);
      const nearby = placedLabels.filter((label) => Math.abs(label.y - labelY) < labelH + gap);
      const candidates = [preferredX, ...nearby.flatMap((label) => [label.x - labelW - gap, label.x + label.width + gap])];
      const labelX =
        candidates
          .filter((left) => left >= 4 && left + labelW <= cw - 4)
          .filter((left) => nearby.every((label) => left + labelW <= label.x || left >= label.x + label.width))
          .sort((a, b) => Math.abs(a - preferredX) - Math.abs(b - preferredX))[0] ?? preferredX;
      placedLabels.push({ x: labelX, y: labelY, width: labelW });

      const accentEdge = active ? (activeShotMeta?.color || "#FACC15") : pColor;
      drawRoundedPanel(ctx, labelX, labelY, labelW, labelH, 8 * u, "rgba(2, 6, 23, 0.78)", accentEdge, active ? 1.5 : 1);

      // Glowing inverted diamond chevron pointer
      const ax = clamp(tipX, labelX + diamondHalf, labelX + labelW - diamondHalf);
      ctx.beginPath();
      ctx.moveTo(ax, arrowY - 1.5 * u);
      ctx.lineTo(ax + diamondHalf, arrowY + diamondH * 0.42);
      ctx.lineTo(ax, tipY);
      ctx.lineTo(ax - diamondHalf, arrowY + diamondH * 0.42);
      ctx.closePath();
      ctx.fillStyle = accentEdge;
      ctx.fill();
      ctx.strokeStyle = "#F8FAFC";
      ctx.lineWidth = 0.8 * u;
      ctx.stroke();

      ctx.fillStyle = TEXT_MAIN;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(p.name, labelX + labelW / 2, labelY + labelH / 2 + 0.3 * u, labelW - 8 * u);

      // Floating rising shot callout micro-chip (0 <= ageSec <= 0.75)
      if (lastShot?.player_id === p.id && lastShotAgeSec >= 0 && lastShotAgeSec <= 0.75 && activeShotMeta) {
        const chipProg = clamp(lastShotAgeSec / 0.75, 0, 1);
        const rise = Math.pow(chipProg, 0.65) * 14 * u;
        const alpha = chipProg > 0.65 ? Math.max(0, (1 - chipProg) / 0.35) : 1;
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.font = `800 ${Math.max(8, Math.round(9 * u))}px "Barlow Condensed", "Be Vietnam Pro", sans-serif`;
        const chipW = Math.max(30 * u, ctx.measureText(activeShotMeta.label).width + 10 * u);
        const chipH = 12.5 * u;
        const chipX = clamp(labelX + labelW / 2 - chipW / 2, 4, cw - chipW - 4);
        const chipY = Math.max(4, labelY - chipH - 3 * u - rise);
        drawRoundedPanel(ctx, chipX, chipY, chipW, chipH, 6 * u, activeShotMeta.color, "#0F172A", 0.8);
        ctx.fillStyle = "#0F172A";
        ctx.fillText(activeShotMeta.label, chipX + chipW / 2, chipY + chipH / 2 + 0.3 * u);
        ctx.restore();
      }
      drawn.playerTags = true;
    }
    ctx.restore();
  }

  // 5. CONSOLIDATED TOP-CENTER GLASS BROADCAST PILL + SLEEK SMASH BANNER
  if (layerState.topBar !== false) {
    ctx.save();
    const rallyElapsed = activeRally ? (idx - activeRally.start_frame) / fps : 0;
    const shotNumStr = String(pastShots.length).padStart(2, "0");
    const leftTxt = activeRally
      ? `PHA ${String(activeRally.id).padStart(2, "0")} · ${rallyElapsed.toFixed(1)}s · ${shotNumStr}`
      : `CHẠM ${shotNumStr}`;
    const hasSpeed = lastShot && lastShot.speed_kmh !== null && lastShot.speed_kmh !== undefined;
    const speedTxt = hasSpeed && lastShot?.speed_kmh !== null ? `${Math.round(lastShot.speed_kmh)} km/h` : "—";
    const shotLabel = activeShotMeta?.label ?? "—";
    const hitterName = lastShot ? (playerMap[lastShot.player_id]?.name || "") : "";
    const midTxt = hitterName ? `${shotLabel} · ${hitterName}` : shotLabel;

    const pillH = Math.round(28 * u);
    const topY = Math.round(10 * u);
    ctx.font = `600 ${Math.round(9.5 * u)}px "Be Vietnam Pro", sans-serif`;
    const leftW = ctx.measureText(leftTxt).width;
    ctx.font = `800 ${Math.round(10.5 * u)}px "Barlow Condensed", "Be Vietnam Pro", sans-serif`;
    const midW = ctx.measureText(midTxt).width + 16 * u;
    ctx.font = `700 ${Math.round(12 * u)}px "Barlow Condensed", sans-serif`;
    const speedW = ctx.measureText(speedTxt).width;

    const pillW = Math.min(cw - 16, Math.round(leftW + midW + speedW + 40 * u));
    const pillX = Math.round((cw - pillW) / 2);

    drawRoundedPanel(
      ctx,
      pillX,
      topY,
      pillW,
      pillH,
      Math.round(pillH / 2),
      GLASS_BG,
      isSmashActive ? "rgba(249, 115, 22, 0.85)" : GLASS_BORDER,
      isSmashActive ? 1.6 : 1
    );

    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    const cyPill = topY + pillH / 2 + 0.5;
    let curX = pillX + 12 * u;

    // Left: Rally & shot counter
    ctx.font = `600 ${Math.round(9.2 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.fillStyle = TEXT_MUTED;
    ctx.fillText(leftTxt, curX, cyPill);
    curX += leftW + 8 * u;

    // Divider
    ctx.fillStyle = "rgba(255,255,255,0.18)";
    ctx.fillRect(curX, topY + 6 * u, 1, pillH - 12 * u);
    curX += 8 * u;

    // Center: Shot type badge
    const badgeH = Math.round(18 * u);
    const badgeY = Math.round(cyPill - badgeH / 2);
    const badgeFill = activeShotMeta ? `${activeShotMeta.color}28` : "rgba(255,255,255,0.06)";
    const badgeStroke = activeShotMeta ? activeShotMeta.color : "rgba(255,255,255,0.18)";
    drawRoundedPanel(ctx, curX, badgeY, midW, badgeH, Math.round(badgeH / 2), badgeFill, badgeStroke, 0.9);
    ctx.font = `800 ${Math.round(10.5 * u)}px "Barlow Condensed", "Be Vietnam Pro", sans-serif`;
    ctx.fillStyle = activeShotMeta?.color ?? TEXT_MUTED;
    ctx.textAlign = "center";
    ctx.fillText(midTxt, curX + midW / 2, cyPill);
    curX += midW + 8 * u;

    // Right: Speed (or — when uncalibrated/null)
    ctx.textAlign = "left";
    ctx.font = `700 ${Math.round(12.5 * u)}px "Barlow Condensed", sans-serif`;
    ctx.fillStyle = isSmashActive ? "#FEF08A" : (hasSpeed ? TEXT_MAIN : TEXT_MUTED);
    ctx.fillText(speedTxt, curX, cyPill);

    drawn.rallyTime = true;
    drawn.rallyCount = true;
    drawn.shotNo = true;
    drawn.shotType = true;
    drawn.shotSpeed = true;
    drawn.shuttleSpeed = true;

    // Sleek Esports Smash Callout Banner below the top-center pill
    if (layerState.lockOn !== false && isSmashActive && lastShot) {
      const prog = clamp(lastShotAgeSec / 1.15, 0, 1);
      const slideIn = prog < 0.14 ? (1 - prog / 0.14) * -10 * u : 0;
      const alpha = prog > 0.78 ? Math.max(0, (1 - prog) / 0.22) : 1;
      const bText = hasSpeed && lastShot.speed_kmh !== null
        ? `SMASH  ·  ${Math.round(lastShot.speed_kmh)} KM/H`
        : "SMASH";
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.font = `900 italic ${Math.round(14 * u)}px "Barlow Condensed", "Impact", sans-serif`;
      const bw = Math.round(ctx.measureText(bText).width + 26 * u);
      const bh = Math.round(22 * u);
      const bx = Math.round((cw - bw) / 2);
      const by = Math.round(topY + pillH + 6 * u + slideIn);
      const grad = ctx.createLinearGradient(bx, by, bx + bw, by);
      grad.addColorStop(0.0, "rgba(234, 88, 12, 0.92)");
      grad.addColorStop(0.5, "rgba(249, 115, 22, 0.95)");
      grad.addColorStop(1.0, "rgba(220, 38, 38, 0.92)");
      drawRoundedPanel(ctx, bx, by, bw, bh, Math.round(bh / 2), undefined, "#FEF08A", 1.2);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.fillStyle = "#FEF9C3";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(bText, bx + bw / 2, by + bh / 2 + 0.5);
      drawn.smashEffect = true;
      ctx.restore();
    }
    ctx.restore();
  }

  const isMobileStage = !forExport && cw <= 420 && ch >= 750;
  const bottomPad = forExport ? Math.round(16 * u) : isMobileStage ? 132 : Math.round(72 * u);

  // 6. BOTTOM-LEFT COMPACT TELEMETRY STRIP (ONLY WHEN COURT CALIBRATED)
  if (layerState.moveTable !== false && isCalibrated) {
    ctx.save();
    const players = matchData.players || [];
    const rowH = Math.round(15.5 * u);
    const boxW = Math.round(166 * u);
    const boxH = Math.round(22 * u + players.length * rowH);
    const boxX = Math.round(12 * u);
    const boxY = ch - bottomPad - boxH;

    drawRoundedPanel(ctx, boxX, boxY, boxW, boxH, 9 * u, "rgba(2, 6, 23, 0.68)", GLASS_BORDER, 1);
    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.max(8, Math.round(8.2 * u))}px "Be Vietnam Pro", sans-serif`;
    ctx.fillText("DI CHUYỂN & NĂNG LƯỢNG", boxX + 9 * u, boxY + 13 * u);

    players.forEach((p, idxP) => {
      const pf = frame.players?.[p.id];
      const ry = boxY + 26 * u + idxP * rowH;
      ctx.fillStyle = playerColorMap[p.id] || p.color || TEXT_MAIN;
      ctx.beginPath();
      ctx.arc(boxX + 11 * u, ry - 3 * u, 2.5 * u, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = TEXT_MAIN;
      ctx.font = `600 ${Math.max(9, Math.round(9.2 * u))}px "Be Vietnam Pro", sans-serif`;
      ctx.fillText(p.name, boxX + 18 * u, ry);

      const kcalVal = pf?.kcal_cum !== null && pf?.kcal_cum !== undefined ? `${pf.kcal_cum.toFixed(1)} kcal` : "—";
      ctx.fillStyle = TEXT_MUTED;
      ctx.font = `500 ${Math.max(8.5, Math.round(8.8 * u))}px "Be Vietnam Pro", sans-serif`;
      ctx.fillText(kcalVal, boxX + 68 * u, ry);

      const distVal = pf?.dist_cum_m !== null && pf?.dist_cum_m !== undefined ? `${pf.dist_cum_m.toFixed(1)}m` : "—";
      ctx.fillStyle = TEXT_MAIN;
      ctx.font = `700 ${Math.max(9, Math.round(9.2 * u))}px "Be Vietnam Pro", sans-serif`;
      const dw = ctx.measureText(distVal).width;
      ctx.fillText(distVal, boxX + boxW - dw - 9 * u, ry);
    });

    drawn.moveTable = true;
    drawn.distCalories = true;
    ctx.restore();
  }

  // 7. BOTTOM-RIGHT HOLOGRAPHIC 2D RADAR (ONLY WHEN COURT CALIBRATED)
  if (layerState.courtMap !== false && frame.court_visible !== false && isCalibrated) {
    ctx.save();
    const mapPanelW = Math.round(78 * u);
    const mapPanelH = Math.round(134 * u);
    const mapPanelX = cw - Math.round(12 * u) - mapPanelW;
    const mapPanelY = ch - bottomPad - mapPanelH;

    drawRoundedPanel(ctx, mapPanelX, mapPanelY, mapPanelW, mapPanelH, 9 * u, "rgba(2, 6, 23, 0.62)", GLASS_BORDER, 1);
    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.round(7.5 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.fillText("SÂN 2D", mapPanelX + 8 * u, mapPanelY + 12 * u);

    const cPad = Math.round(7 * u);
    const cX = mapPanelX + cPad;
    const cY = mapPanelY + Math.round(18 * u);
    const cW = mapPanelW - cPad * 2;
    const cH = mapPanelH - Math.round(25 * u);

    ctx.fillStyle = "rgba(6, 78, 59, 0.62)";
    ctx.fillRect(cX, cY, cW, cH);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.42)";
    ctx.lineWidth = 1;
    ctx.strokeRect(cX, cY, cW, cH);

    const netY = cY + cH * 0.5;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
    ctx.beginPath();
    ctx.moveTo(cX, netY);
    ctx.lineTo(cX + cW, netY);
    ctx.stroke();

    const shortOff = (1.98 / 13.4) * cH;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.24)";
    ctx.beginPath();
    ctx.moveTo(cX, netY - shortOff);
    ctx.lineTo(cX + cW, netY - shortOff);
    ctx.moveTo(cX, netY + shortOff);
    ctx.lineTo(cX + cW, netY + shortOff);
    ctx.moveTo(cX + cW * 0.5, cY);
    ctx.lineTo(cX + cW * 0.5, netY - shortOff);
    ctx.moveTo(cX + cW * 0.5, netY + shortOff);
    ctx.lineTo(cX + cW * 0.5, cY + cH);
    ctx.stroke();

    const courtWidthM = matchData.court?.dims_m?.width || 6.1;
    const courtLengthM = matchData.court?.dims_m?.length || 13.4;

    for (const { player: p, color: pColor, sample } of sampledPlayers) {
      // 20-frame fading trail
      const startK = Math.max(0, idx - 20);
      for (let k = startK + 1; k <= idx; k++) {
        const aPt = matchData.frames[k - 1]?.players?.[p.id]?.foot_court_m;
        const bPt = matchData.frames[k]?.players?.[p.id]?.foot_court_m;
        if (!aPt || !bPt) continue;
        const ratio = (k - startK) / Math.max(1, idx - startK);
        ctx.save();
        ctx.globalAlpha = ratio * 0.65;
        ctx.strokeStyle = pColor;
        ctx.lineWidth = Math.max(1.0, (0.8 + ratio * 1.4) * u);
        ctx.beginPath();
        ctx.moveTo(cX + clamp(aPt[0] / courtWidthM, 0, 1) * cW, cY + clamp(aPt[1] / courtLengthM, 0, 1) * cH);
        ctx.lineTo(cX + clamp(bPt[0] / courtWidthM, 0, 1) * cW, cY + clamp(bPt[1] / courtLengthM, 0, 1) * cH);
        ctx.stroke();
        ctx.restore();
      }

      if (sample?.footCourtM) {
        const px = cX + clamp(sample.footCourtM[0] / courtWidthM, 0, 1) * cW;
        const py = cY + clamp(sample.footCourtM[1] / courtLengthM, 0, 1) * cH;
        ctx.beginPath();
        ctx.arc(px, py, 3.6 * u, 0, Math.PI * 2);
        ctx.fillStyle = pColor;
        ctx.fill();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.1;
        ctx.stroke();
      }
    }

    // Pulsing shuttle ping on 2D radar
    const shSample = sampleShuttleAtTime(matchData.frames, fExact);
    if (shSample?.visible && matchData.court?.homography_img_to_court) {
      const sc = projectImgToCourtPx(matchData.court.homography_img_to_court, shSample.x, shSample.y);
      if (sc && sc[0] >= -1.0 && sc[0] <= courtWidthM + 1.0 && sc[1] >= -1.0 && sc[1] <= courtLengthM + 1.0) {
        const sx2d = cX + clamp(sc[0] / courtWidthM, 0, 1) * cW;
        const sy2d = cY + clamp(sc[1] / courtLengthM, 0, 1) * cH;
        const pingR = (3.5 + 3.0 * ((tSec * 2.2) % 1)) * u;
        ctx.save();
        ctx.globalAlpha = 1 - ((tSec * 2.2) % 1);
        ctx.strokeStyle = "#FACC15";
        ctx.lineWidth = 1.0;
        ctx.beginPath();
        ctx.arc(sx2d, sy2d, pingR, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();

        ctx.beginPath();
        ctx.arc(sx2d, sy2d, 2.3 * u, 0, Math.PI * 2);
        ctx.fillStyle = "#FEF08A";
        ctx.fill();
        ctx.strokeStyle = "#0F172A";
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }
    }

    drawn.courtMap = true;
    ctx.restore();
  }

  return { frameIdx: idx, t: frame.t, drawn };
}
