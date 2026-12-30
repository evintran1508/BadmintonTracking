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

const SHUTTLE_HEX = "#FACC15";
const SHUTTLE_RGB: [number, number, number] = [250, 204, 21];
const SHUTTLE_CORE = "#FEF9C3";

interface ShotStyle {
  label: string;
  color: string;
  bannerSize: number;
  chipSize: number;
  durationSec: number;
  isHero: boolean;
}

const SHOT_STYLE: Record<string, ShotStyle> = {
  Smash: { label: "SMASH", color: "#FACC15", bannerSize: 23, chipSize: 13.5, durationSec: 1.25, isHero: true },
  Clear: { label: "CLEAR", color: "#38BDF8", bannerSize: 13.5, chipSize: 10.5, durationSec: 0.85, isHero: false },
  Drop: { label: "DROP", color: "#34D399", bannerSize: 13.5, chipSize: 10.5, durationSec: 0.85, isHero: false },
  Net: { label: "NET", color: "#C084FC", bannerSize: 13.5, chipSize: 10.5, durationSec: 0.85, isHero: false },
  Drive: { label: "DRIVE", color: "#FB923C", bannerSize: 13.5, chipSize: 10.5, durationSec: 0.85, isHero: false },
  Lift: { label: "LIFT", color: "#F472B6", bannerSize: 13.5, chipSize: 10.5, durationSec: 0.85, isHero: false },
  Serve: { label: "SERVE", color: "#2DD4BF", bannerSize: 13.5, chipSize: 10.5, durationSec: 0.85, isHero: false },
};

function drawBroadcastText(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  fillStyle: string,
  maxWidth?: number
) {
  ctx.save();
  ctx.shadowColor = "rgba(0, 0, 0, 0.90)";
  ctx.shadowBlur = 7;
  ctx.shadowOffsetX = 0;
  ctx.shadowOffsetY = 1.5;
  ctx.fillStyle = fillStyle;
  if (maxWidth !== undefined) {
    ctx.fillText(text, x, y, maxWidth);
  } else {
    ctx.fillText(text, x, y);
  }
  ctx.restore();
}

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
    const msg = `Ngoài đoạn đã phân tích · ${fmt(startFrame / fps)} - ${fmt(endFrame / fps)}`;
    ctx.save();
    const scrim = ctx.createLinearGradient(0, 0, 0, Math.round(48 * u));
    scrim.addColorStop(0.0, "rgba(2, 6, 23, 0.56)");
    scrim.addColorStop(1.0, "rgba(2, 6, 23, 0.0)");
    ctx.fillStyle = scrim;
    ctx.fillRect(0, 0, cw, Math.round(48 * u));
    ctx.font = `700 ${Math.round(11 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    drawBroadcastText(ctx, msg, cw * 0.5, Math.round(19 * u), "#FEF08A", cw - 24);
    ctx.restore();
  }

  if (layerState.courtMap !== false && isCalibrated && videoFrameIdx >= 0) {
    const isMobileStage = cw <= 420 && ch >= 750;
    const bottomPad = isMobileStage ? 132 : Math.round(72 * u);
    const cW = Math.round(62 * u);
    const cH = Math.round(112 * u);
    const cX = cw - Math.round(14 * u) - cW;
    const cY = ch - bottomPad - cH;
    ctx.save();
    ctx.fillStyle = "rgba(6, 78, 59, 0.34)";
    ctx.fillRect(cX, cY, cW, cH);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
    ctx.lineWidth = 1;
    ctx.strokeRect(cX, cY, cW, cH);
    const netY = cY + cH * 0.5;
    ctx.beginPath();
    ctx.moveTo(cX, netY);
    ctx.lineTo(cX + cW, netY);
    ctx.stroke();
    ctx.font = `700 ${Math.round(8.5 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    drawBroadcastText(ctx, "SÂN 2D", cX + cW, cY - Math.round(4 * u), "rgba(241,245,249,0.88)");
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
  const activeShotStyle = lastShot?.shot_type ? SHOT_STYLE[lastShot.shot_type] : undefined;
  const activeShotLabel = activeShotStyle?.label;
  const isSmashActive = Boolean(
    lastShot && activeShotStyle?.isHero && lastShotAgeSec >= -0.02 && lastShotAgeSec <= activeShotStyle.durationSec
  );

  const sampledPlayers = (matchData.players || []).map((p) => ({
    player: p,
    color: playerColorMap[p.id] || "#38BDF8",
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
      // Locked single player color throughout the video — intensity pulses on strike without changing hue.
      const [nr, ng, nb] = liftNeonRgb(pColor);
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

      // 6) Expanding racket-contact floor shockwave (keeps locked player color)
      if (isStrikePulse && lastShot) {
        const prog = clamp(lastShotAgeSec / 0.42, 0, 1);
        const ease = 1 - Math.pow(1 - prog, 3);
        const waveScale = 1.0 + 0.95 * ease;
        ctx.save();
        ctx.globalAlpha = 1 - prog;
        drawEllipticalArcStroke(
          ctx,
          rx * waveScale,
          ry * waveScale,
          0,
          Math.PI * 2,
          Math.max(1.2, (3.4 - 2.0 * prog) * u),
          `rgb(${nr}, ${ng}, ${nb})`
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
          drawTaperedRibbon(ctx, arcPts, sx, sy, u, 3.6, SHUTTLE_RGB, SHUTTLE_CORE);
        }
      }
    }
  }

  // 3. SHUTTLECOCK SILKY CATMULL-ROM RIBBON, MICRO-LOCK RETICLE & IMPACT SHOCKWAVE (SINGLE FIXED AMBER COLOR)
  if (layerState.lockOn !== false && frame.court_visible !== false) {
    const shSample = sampleShuttleAtTime(matchData.frames, fExact);
    if (shSample?.visible) {
      const ribbonRgb: [number, number, number] = SHUTTLE_RGB;
      const ribbonCore = SHUTTLE_CORE;
      const ribbon = sampleShuttleRibbon(matchData.frames, fExact, isSmashActive ? 16 : 13, 5);
      if (ribbon.length >= 2) {
        drawTaperedRibbon(ctx, ribbon, sx, sy, u, isSmashActive ? 5.6 : 4.6, ribbonRgb, ribbonCore);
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
        const [sr, sg, sb] = SHUTTLE_RGB;

        ctx.save();
        ctx.translate(hitPt[0] * sx, hitPt[1] * sy);
        ctx.rotate(tilt);
        ctx.globalAlpha = 1 - prog;
        ctx.beginPath();
        ctx.ellipse(0, 0, (4 + 14 * ease) * u, (8 + 26 * ease) * u, 0, 0, Math.PI * 2);
        ctx.strokeStyle = `rgb(${sr}, ${sg}, ${sb})`;
        ctx.lineWidth = Math.max(1.2, (2.8 - 1.8 * prog) * u);
        ctx.stroke();

        if (lastShot.shot_type === "Smash") {
          for (let k = 0; k < 8; k++) {
            const ang = (k * Math.PI) / 4 + 0.2;
            const d0 = (4 + 22 * ease) * u;
            const d1 = d0 + (7 - 4 * prog) * u;
            ctx.beginPath();
            ctx.moveTo(Math.cos(ang) * d0, Math.sin(ang) * d0);
            ctx.lineTo(Math.cos(ang) * d1, Math.sin(ang) * d1);
            ctx.strokeStyle = k % 2 === 0 ? SHUTTLE_CORE : SHUTTLE_HEX;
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
      const diamondH = 6 * u;
      const diamondHalf = 4.2 * u;
      const labelH = 15 * u;
      const tipX = clamp(x * sx, diamondHalf + 2, cw - diamondHalf - 2);
      const tipY = clamp(y * sy - 4 * u, labelH + diamondH + 6, ch - 4);
      const arrowY = tipY - diamondH;

      const nameText = p.name.toUpperCase();
      ctx.font = `800 ${Math.max(10.5, Math.round(11.5 * u))}px "Barlow Condensed", "Be Vietnam Pro", sans-serif`;
      const labelW = Math.min(cw - 8, Math.max(24 * u, ctx.measureText(nameText).width + 8 * u));
      const labelY = arrowY - labelH;
      const gap = 4 * u;
      const preferredX = clamp(tipX - labelW / 2, 4, cw - labelW - 4);
      const nearby = placedLabels.filter((label) => Math.abs(label.y - labelY) < labelH + gap);
      const candidates = [preferredX, ...nearby.flatMap((label) => [label.x - labelW - gap, label.x + label.width + gap])];
      const labelX =
        candidates
          .filter((left) => left >= 4 && left + labelW <= cw - 4)
          .filter((left) => nearby.every((label) => left + labelW <= label.x || left >= label.x + label.width))
          .sort((a, b) => Math.abs(a - preferredX) - Math.abs(b - preferredX))[0] ?? preferredX;
      placedLabels.push({ x: labelX, y: labelY, width: labelW });

      // Borderless broadcast typography: crisp name + thin fixed-color underline + sleek downward triangle pointer
      const ax = clamp(tipX, labelX + diamondHalf, labelX + labelW - diamondHalf);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const textCy = labelY + labelH * 0.44;
      ctx.save();
      ctx.lineWidth = Math.max(2.6, 3.2 * u);
      ctx.lineJoin = "round";
      ctx.strokeStyle = "rgba(2, 6, 23, 0.85)";
      ctx.strokeText(nameText, labelX + labelW / 2, textCy, labelW);
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(nameText, labelX + labelW / 2, textCy, labelW);
      ctx.restore();

      const barW = Math.min(labelW - 2, Math.max(16 * u, labelW * 0.72));
      ctx.fillStyle = pColor;
      ctx.fillRect(labelX + (labelW - barW) / 2, arrowY - 2.2 * u, barW, active ? 2.4 * u : 1.8 * u);

      ctx.beginPath();
      ctx.moveTo(ax - diamondHalf * 0.85, arrowY);
      ctx.lineTo(ax + diamondHalf * 0.85, arrowY);
      ctx.lineTo(ax, tipY);
      ctx.closePath();
      ctx.fillStyle = pColor;
      ctx.fill();

      // Floating rising shot label (borderless crisp text, no rounded pill)
      if (lastShot?.player_id === p.id && lastShotAgeSec >= 0 && lastShotAgeSec <= 0.75 && activeShotStyle) {
        const chipProg = clamp(lastShotAgeSec / 0.75, 0, 1);
        const rise = Math.pow(chipProg, 0.65) * 14 * u;
        const alpha = chipProg > 0.65 ? Math.max(0, (1 - chipProg) / 0.35) : 1;
        ctx.save();
        ctx.globalAlpha = alpha;
        const chipWeight = activeShotStyle.isHero ? "900 italic" : "800";
        const chipPx = Math.max(activeShotStyle.isHero ? 12 : 9.5, Math.round(activeShotStyle.chipSize * u));
        ctx.font = `${chipWeight} ${chipPx}px "Barlow Condensed", "Be Vietnam Pro", sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        drawBroadcastText(ctx, activeShotStyle.label, labelX + labelW / 2, Math.max(16, labelY - 2 * u - rise), activeShotStyle.color);
        ctx.restore();
      }
      drawn.playerTags = true;
    }
    ctx.restore();
  }

  // 5. BORDERLESS BWF-STYLE TOP BROADCAST TELEMETRY STRIP (NO ROUNDED PILL BOX)
  if (layerState.topBar !== false) {
    ctx.save();
    const scrimH = Math.round(62 * u);
    const topScrim = ctx.createLinearGradient(0, 0, 0, scrimH);
    topScrim.addColorStop(0.0, "rgba(2, 6, 23, 0.62)");
    topScrim.addColorStop(0.6, "rgba(2, 6, 23, 0.24)");
    topScrim.addColorStop(1.0, "rgba(2, 6, 23, 0.0)");
    ctx.fillStyle = topScrim;
    ctx.fillRect(0, 0, cw, scrimH);

    const rallyElapsed = activeRally ? (idx - activeRally.start_frame) / fps : 0;
    const shotNumStr = String(pastShots.length).padStart(2, "0");
    const leftTxt = activeRally
      ? `PHA ${String(activeRally.id).padStart(2, "0")}  ${rallyElapsed.toFixed(1)}S  #${shotNumStr}`
      : `CHẠM #${shotNumStr}`;
    const hasSpeed = lastShot && lastShot.speed_kmh !== null && lastShot.speed_kmh !== undefined;
    const speedNumTxt = hasSpeed && lastShot?.speed_kmh !== null ? `${Math.round(lastShot.speed_kmh)}` : "—";
    const speedUnitTxt = hasSpeed ? " KM/H" : "";
    const shotLabel = activeShotLabel ?? "—";
    const shotColor = activeShotStyle?.color ?? "#FFFFFF";
    const hitterName = lastShot ? (playerMap[lastShot.player_id]?.name || "").toUpperCase() : "";
    const hitterSuffix = hitterName ? ` · ${hitterName}` : "";
    const hitterColor = lastShot ? (playerColorMap[lastShot.player_id] || SHUTTLE_HEX) : SHUTTLE_HEX;

    const topY = Math.round(11 * u);
    const rowH = Math.round(22 * u);
    const cyRow = topY + rowH * 0.5;
    const sepGap = Math.round(11 * u);

    ctx.font = `700 ${Math.round(10.5 * u)}px "Be Vietnam Pro", sans-serif`;
    const leftW = ctx.measureText(leftTxt).width;
    ctx.font = `800 ${Math.round(15 * u)}px "Barlow Condensed", "Be Vietnam Pro", sans-serif`;
    const shotTokW = ctx.measureText(shotLabel).width;
    const hitterTokW = hitterSuffix ? ctx.measureText(hitterSuffix).width : 0;
    const midW = shotTokW + hitterTokW;
    ctx.font = `800 ${Math.round(18 * u)}px "Barlow Condensed", sans-serif`;
    const speedNumW = ctx.measureText(speedNumTxt).width;
    ctx.font = `700 ${Math.round(10 * u)}px "Be Vietnam Pro", sans-serif`;
    const speedUnitW = speedUnitTxt ? ctx.measureText(speedUnitTxt).width : 0;

    const totalW = Math.min(cw - 24, 3 * u + 7 * u + leftW + sepGap + 1 + sepGap + midW + sepGap + 1 + sepGap + speedNumW + speedUnitW);
    let curX = Math.round((cw - totalW) * 0.5);

    // Thin vertical accent stripe in fixed hitter color (no box border)
    ctx.fillStyle = hitterColor;
    ctx.fillRect(curX, topY + 2 * u, Math.max(2, 2.6 * u), rowH - 4 * u);
    curX += 3 * u + 7 * u;

    ctx.textBaseline = "middle";
    ctx.textAlign = "left";

    // Left: Rally & shot counter
    ctx.font = `700 ${Math.round(10.5 * u)}px "Be Vietnam Pro", sans-serif`;
    drawBroadcastText(ctx, leftTxt, curX, cyRow, "rgba(226, 232, 240, 0.94)");
    curX += leftW + sepGap;

    // Hairline vertical divider
    ctx.fillStyle = "rgba(255, 255, 255, 0.36)";
    ctx.fillRect(curX, topY + 4 * u, 1, rowH - 8 * u);
    curX += 1 + sepGap;

    // Center: Shot type in distinct fixed shot color + hitter name in crisp white
    ctx.font = `800 ${Math.round(15 * u)}px "Barlow Condensed", "Be Vietnam Pro", sans-serif`;
    drawBroadcastText(ctx, shotLabel, curX, cyRow + 0.5 * u, shotColor);
    if (hitterSuffix) {
      drawBroadcastText(ctx, hitterSuffix, curX + shotTokW, cyRow + 0.5 * u, "#F8FAFC");
    }
    curX += midW + sepGap;

    // Hairline vertical divider
    ctx.fillStyle = "rgba(255, 255, 255, 0.36)";
    ctx.fillRect(curX, topY + 4 * u, 1, rowH - 8 * u);
    curX += 1 + sepGap;

    // Right: Speed readout
    ctx.font = `800 ${Math.round(18 * u)}px "Barlow Condensed", sans-serif`;
    drawBroadcastText(ctx, speedNumTxt, curX, cyRow + 0.5 * u, hasSpeed ? "#FFFFFF" : "rgba(203, 213, 225, 0.72)");
    if (speedUnitTxt) {
      ctx.font = `700 ${Math.round(9.5 * u)}px "Be Vietnam Pro", sans-serif`;
      drawBroadcastText(ctx, speedUnitTxt, curX + speedNumW, cyRow + 1.5 * u, "rgba(226, 232, 240, 0.88)");
    }

    drawn.rallyTime = true;
    drawn.rallyCount = true;
    drawn.shotNo = true;
    drawn.shotType = true;
    drawn.shotSpeed = true;
    drawn.shuttleSpeed = true;

    // Clean borderless shot callout beneath top bar: large yellow SMASH, smaller colored label for other shots
    if (
      layerState.lockOn !== false &&
      lastShot &&
      activeShotStyle &&
      lastShotAgeSec >= -0.02 &&
      lastShotAgeSec <= activeShotStyle.durationSec
    ) {
      const prog = clamp(lastShotAgeSec / activeShotStyle.durationSec, 0, 1);
      const slideIn = prog < 0.14 ? (1 - prog / 0.14) * -8 * u : 0;
      const alpha = prog > 0.78 ? Math.max(0, (1 - prog) / 0.22) : 1;
      const bText = hasSpeed && lastShot.speed_kmh !== null
        ? `${activeShotStyle.label}  ${Math.round(lastShot.speed_kmh)} KM/H`
        : activeShotStyle.label;
      const fontPx = Math.round(activeShotStyle.bannerSize * u);
      const barH = Math.max(activeShotStyle.isHero ? 2.0 : 1.3, (activeShotStyle.isHero ? 2.4 : 1.5) * u);
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.font = activeShotStyle.isHero
        ? `900 italic ${fontPx}px "Barlow Condensed", "Impact", sans-serif`
        : `800 ${fontPx}px "Barlow Condensed", "Be Vietnam Pro", sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const syBanner = Math.round(topY + rowH + 5 * u + slideIn);
      const tw = ctx.measureText(bText).width;
      drawBroadcastText(ctx, bText, cw * 0.5, syBanner, activeShotStyle.color);
      ctx.fillStyle = activeShotStyle.color;
      ctx.fillRect(cw * 0.5 - tw * 0.5, syBanner + Math.round(fontPx * 1.06), tw, barH);
      if (activeShotStyle.isHero) {
        drawn.smashEffect = true;
      }
      ctx.restore();
    }
    ctx.restore();
  }

  const isMobileStage = !forExport && cw <= 420 && ch >= 750;
  const bottomPad = forExport ? Math.round(18 * u) : isMobileStage ? 132 : Math.round(74 * u);

  // 6. BOTTOM-LEFT BORDERLESS TELEMETRY TYPOGRAPHY (WORKS ON ALL VIDEOS)
  // Real meters & kcal on every camera angle; unmeasurable values show an honest dash.
  if (layerState.moveTable !== false && (matchData.players?.length || 0) > 0) {
    ctx.save();
    const players = matchData.players || [];
    const hasMeters = players.some((p) => {
      const pf = frame.players?.[p.id];
      return pf?.dist_cum_m !== null && pf?.dist_cum_m !== undefined;
    });

    const rowH = Math.round(18 * u);
    const boxW = Math.round(156 * u);
    const boxH = Math.round(18 * u + players.length * rowH);
    const boxX = Math.round(14 * u);
    const boxY = ch - bottomPad - boxH;

    // Soft feathered corner scrim (full canvas clip so zero rectangle edge is ever visible)
    const blScrim = ctx.createRadialGradient(
      boxX + boxW * 0.28,
      boxY + boxH * 0.72,
      8 * u,
      boxX + boxW * 0.42,
      boxY + boxH * 0.55,
      boxW * 1.05
    );
    blScrim.addColorStop(0.0, "rgba(2, 6, 23, 0.46)");
    blScrim.addColorStop(0.55, "rgba(2, 6, 23, 0.20)");
    blScrim.addColorStop(1.0, "rgba(2, 6, 23, 0.0)");
    ctx.fillStyle = blScrim;
    ctx.fillRect(0, 0, cw, ch);

    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.font = `700 ${Math.max(8, Math.round(8.5 * u))}px "Be Vietnam Pro", sans-serif`;
    drawBroadcastText(ctx, "DI CHUYỂN", boxX, boxY + 6 * u, "rgba(226, 232, 240, 0.85)");
    ctx.fillStyle = "rgba(255, 255, 255, 0.28)";
    ctx.fillRect(boxX, boxY + 13 * u, boxW, 1);

    players.forEach((p, idxP) => {
      const pf = frame.players?.[p.id];
      const ry = boxY + 24 * u + idxP * rowH;
      const pCol = playerColorMap[p.id] || "#38BDF8";
      ctx.fillStyle = pCol;
      ctx.fillRect(boxX, ry - 5.5 * u, Math.max(2.2, 2.5 * u), 11 * u);

      ctx.font = `700 ${Math.max(10, Math.round(10.5 * u))}px "Be Vietnam Pro", sans-serif`;
      drawBroadcastText(ctx, p.name, boxX + 8 * u, ry, "#FFFFFF", 56 * u);

      const kcalVal = pf?.kcal_cum !== null && pf?.kcal_cum !== undefined ? `${pf.kcal_cum.toFixed(1)} kcal` : "—";
      ctx.font = `500 ${Math.max(8.5, Math.round(9 * u))}px "Be Vietnam Pro", sans-serif`;
      drawBroadcastText(ctx, kcalVal, boxX + 66 * u, ry, "rgba(226, 232, 240, 0.82)");

      const distVal = pf?.dist_cum_m !== null && pf?.dist_cum_m !== undefined ? `${pf.dist_cum_m.toFixed(1)}m` : "—";
      ctx.textAlign = "right";
      ctx.font = `800 ${Math.max(11, Math.round(12.5 * u))}px "Barlow Condensed", sans-serif`;
      drawBroadcastText(ctx, distVal, boxX + boxW, ry, "#FFFFFF");
      ctx.textAlign = "left";
    });
    drawn.moveTable = true;
    drawn.distCalories = hasMeters;
    ctx.restore();
  }

  // 7. BOTTOM-RIGHT BORDERLESS 2D COURT RADAR (ONLY WHEN COURT CALIBRATED)
  if (layerState.courtMap !== false && frame.court_visible !== false && isCalibrated) {
    ctx.save();
    const cW = Math.round(64 * u);
    const cH = Math.round(114 * u);
    const cX = cw - Math.round(14 * u) - cW;
    const cY = ch - bottomPad - cH;

    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.font = `800 ${Math.round(9 * u)}px "Barlow Condensed", "Be Vietnam Pro", sans-serif`;
    drawBroadcastText(ctx, "SÂN 2D", cX + cW, cY - Math.round(4 * u), "rgba(255, 255, 255, 0.94)");

    ctx.fillStyle = "rgba(6, 78, 59, 0.40)";
    ctx.fillRect(cX, cY, cW, cH);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.62)";
    ctx.lineWidth = 1;
    ctx.strokeRect(cX, cY, cW, cH);

    const netY = cY + cH * 0.5;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.90)";
    ctx.beginPath();
    ctx.moveTo(cX, netY);
    ctx.lineTo(cX + cW, netY);
    ctx.stroke();

    const shortOff = (1.98 / 13.4) * cH;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.30)";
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
