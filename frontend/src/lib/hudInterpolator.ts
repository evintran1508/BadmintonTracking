import type { FrameRecord } from "../types/match";

export interface Point2D {
  x: number;
  y: number;
}

export interface InterpolatedShuttle {
  x: number;
  y: number;
  visible: boolean;
  vx: number;
  vy: number;
  speedPx: number;
}

export interface RibbonSample {
  x: number;
  y: number;
  t: number; // 0 = oldest tail, 1 = head
}

export interface InterpolatedPlayer {
  footPx: [number, number] | null;
  bboxPx: [number, number, number, number] | null;
  posePx: Array<[number, number] | null> | null;
  footCourtM: [number, number] | null;
  vxPx: number;
  vyPx: number;
  speedPx: number;
  distCumM: number | null;
  kcalCum: number | null;
  speedMps: number | null;
  energy: number;
  conf: number;
}

export function catmullRom1D(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
  );
}

export function catmullRom2D(p0: Point2D, p1: Point2D, p2: Point2D, p3: Point2D, t: number): Point2D {
  return {
    x: catmullRom1D(p0.x, p1.x, p2.x, p3.x, t),
    y: catmullRom1D(p0.y, p1.y, p2.y, p3.y, t),
  };
}

function getShuttlePt(frames: FrameRecord[], idx: number): Point2D | null {
  if (idx < 0 || idx >= frames.length) return null;
  const fr = frames[idx];
  if (!fr || fr.court_visible === false) return null;
  const sf = fr.shuttle;
  if (!sf?.visible || sf.x_px === null || sf.y_px === null || sf.x_px === undefined || sf.y_px === undefined) {
    return null;
  }
  return { x: sf.x_px, y: sf.y_px };
}

function distPt(a: Point2D, b: Point2D): number {
  return Math.hypot(b.x - a.x, b.y - a.y);
}

export function sampleShuttleAtTime(
  frames: FrameRecord[],
  exactFrame: number,
  maxStepPx = 145
): InterpolatedShuttle | null {
  if (!frames.length) return null;
  const clamped = Math.max(0, Math.min(frames.length - 1, exactFrame));
  const i1 = Math.floor(clamped);
  const i2 = Math.min(frames.length - 1, i1 + 1);
  const alpha = clamped - i1;

  const p1 = getShuttlePt(frames, i1);
  const p2 = getShuttlePt(frames, i2);

  if (!p1 && !p2) return null;
  if (p1 && (!p2 || i1 === i2 || alpha < 1e-4)) {
    const p0 = getShuttlePt(frames, i1 - 1);
    const vx = p0 && distPt(p0, p1) <= maxStepPx ? p1.x - p0.x : 0;
    const vy = p0 && distPt(p0, p1) <= maxStepPx ? p1.y - p0.y : 0;
    return { x: p1.x, y: p1.y, visible: true, vx, vy, speedPx: Math.hypot(vx, vy) };
  }
  if (!p1 && p2) {
    return alpha >= 0.5 ? { x: p2.x, y: p2.y, visible: true, vx: 0, vy: 0, speedPx: 0 } : null;
  }
  if (!p1 || !p2) return null;

  const spanDist = distPt(p1, p2);
  if (spanDist > maxStepPx) {
    const pick = alpha < 0.5 ? p1 : p2;
    return { x: pick.x, y: pick.y, visible: true, vx: 0, vy: 0, speedPx: 0 };
  }

  const rawP0 = getShuttlePt(frames, i1 - 1);
  const rawP3 = getShuttlePt(frames, i2 + 1);
  const p0 = rawP0 && distPt(rawP0, p1) <= maxStepPx ? rawP0 : { x: p1.x - (p2.x - p1.x), y: p1.y - (p2.y - p1.y) };
  const p3 = rawP3 && distPt(p2, rawP3) <= maxStepPx ? rawP3 : { x: p2.x + (p2.x - p1.x), y: p2.y + (p2.y - p1.y) };

  const cur = catmullRom2D(p0, p1, p2, p3, alpha);
  const dt = 0.05;
  const ahead = catmullRom2D(p0, p1, p2, p3, Math.min(1, alpha + dt));
  const behind = catmullRom2D(p0, p1, p2, p3, Math.max(0, alpha - dt));
  const dAlpha = Math.max(1e-3, Math.min(1, alpha + dt) - Math.max(0, alpha - dt));
  const vx = (ahead.x - behind.x) / dAlpha;
  const vy = (ahead.y - behind.y) / dAlpha;

  return {
    x: cur.x,
    y: cur.y,
    visible: true,
    vx,
    vy,
    speedPx: Math.hypot(vx, vy),
  };
}

export function sampleShuttleRibbon(
  frames: FrameRecord[],
  exactFrame: number,
  trailFrames = 14,
  subSteps = 5,
  maxStepPx = 145
): RibbonSample[] {
  if (!frames.length) return [];
  const clamped = Math.max(0, Math.min(frames.length - 1, exactFrame));
  const headIdx = Math.floor(clamped);

  // Collect contiguous visible anchors backward from head allowing up to 2 missed frames
  const anchors: Array<{ f: number; x: number; y: number }> = [];
  let missRun = 0;
  const headSample = sampleShuttleAtTime(frames, clamped, maxStepPx);
  if (!headSample?.visible) return [];

  for (let k = headIdx; k >= Math.max(0, headIdx - trailFrames); k--) {
    const pt = getShuttlePt(frames, k);
    if (!pt) {
      missRun += 1;
      if (missRun > 2) break;
      continue;
    }
    missRun = 0;
    if (anchors.length > 0) {
      const newer = anchors[anchors.length - 1];
      const df = Math.max(1, newer.f - k);
      if (Math.hypot(newer.x - pt.x, newer.y - pt.y) > maxStepPx * df) break;
    }
    anchors.push({ f: k, x: pt.x, y: pt.y });
  }
  anchors.reverse();

  // Replace/append the exact sub-frame head position
  if (anchors.length === 0 || clamped - anchors[anchors.length - 1].f > 1e-3) {
    anchors.push({ f: clamped, x: headSample.x, y: headSample.y });
  } else {
    anchors[anchors.length - 1] = { f: clamped, x: headSample.x, y: headSample.y };
  }

  if (anchors.length < 2) return [];

  const samples: RibbonSample[] = [];
  const segCount = anchors.length - 1;
  const fStart = anchors[0].f;
  const fSpan = Math.max(1e-3, clamped - fStart);

  for (let i = 0; i < segCount; i++) {
    const p1 = anchors[i];
    const p2 = anchors[i + 1];
    const p0 = i > 0 ? anchors[i - 1] : { f: p1.f - 1, x: p1.x - (p2.x - p1.x), y: p1.y - (p2.y - p1.y) };
    const p3 = i + 2 < anchors.length ? anchors[i + 2] : { f: p2.f + 1, x: p2.x + (p2.x - p1.x), y: p2.y + (p2.y - p1.y) };
    const steps = i === segCount - 1 ? subSteps : Math.max(2, subSteps);
    for (let s = 0; s < steps; s++) {
      const u = s / steps;
      const pt = catmullRom2D(p0, p1, p2, p3, u);
      const fVal = p1.f + (p2.f - p1.f) * u;
      samples.push({ x: pt.x, y: pt.y, t: Math.max(0, Math.min(1, (fVal - fStart) / fSpan)) });
    }
  }
  samples.push({ x: headSample.x, y: headSample.y, t: 1.0 });
  return samples;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function samplePlayerAtTime(
  frames: FrameRecord[],
  playerId: string,
  exactFrame: number,
  maxJumpPx = 150
): InterpolatedPlayer | null {
  if (!frames.length) return null;
  const clamped = Math.max(0, Math.min(frames.length - 1, exactFrame));
  const i1 = Math.floor(clamped);
  const i2 = Math.min(frames.length - 1, i1 + 1);
  const alpha = clamped - i1;

  const p1 = frames[i1]?.players?.[playerId];
  const p2 = frames[i2]?.players?.[playerId];
  if (!p1 && !p2) return null;
  if (!p1 || (p1.conf <= 0.1 && !p1.bbox_px && !p1.foot_px)) return null;

  const canBlend =
    Boolean(p2) &&
    i2 !== i1 &&
    (p2!.conf > 0.1 || Boolean(p2!.bbox_px) || Boolean(p2!.foot_px)) &&
    frames[i1]?.court_visible !== false &&
    frames[i2]?.court_visible !== false;

  let footPx: [number, number] | null = p1.foot_px ? [p1.foot_px[0], p1.foot_px[1]] : null;
  let vxPx = 0;
  let vyPx = 0;

  if (canBlend && p1.foot_px && p2!.foot_px) {
    const f1: Point2D = { x: p1.foot_px[0], y: p1.foot_px[1] };
    const f2: Point2D = { x: p2!.foot_px[0], y: p2!.foot_px[1] };
    if (distPt(f1, f2) <= maxJumpPx) {
      const f0Raw = frames[i1 - 1]?.players?.[playerId]?.foot_px;
      const f3Raw = frames[i2 + 1]?.players?.[playerId]?.foot_px;
      const f0: Point2D =
        f0Raw && distPt({ x: f0Raw[0], y: f0Raw[1] }, f1) <= maxJumpPx
          ? { x: f0Raw[0], y: f0Raw[1] }
          : { x: f1.x - (f2.x - f1.x), y: f1.y - (f2.y - f1.y) };
      const f3: Point2D =
        f3Raw && distPt(f2, { x: f3Raw[0], y: f3Raw[1] }) <= maxJumpPx
          ? { x: f3Raw[0], y: f3Raw[1] }
          : { x: f2.x + (f2.x - f1.x), y: f2.y + (f2.y - f1.y) };
      const cur = catmullRom2D(f0, f1, f2, f3, alpha);
      footPx = [cur.x, cur.y];
      vxPx = f2.x - f1.x;
      vyPx = f2.y - f1.y;
    }
  } else if (p1.foot_px) {
    const prev = frames[i1 - 1]?.players?.[playerId]?.foot_px;
    if (prev && Math.hypot(p1.foot_px[0] - prev[0], p1.foot_px[1] - prev[1]) <= maxJumpPx) {
      vxPx = p1.foot_px[0] - prev[0];
      vyPx = p1.foot_px[1] - prev[1];
    }
  }

  let bboxPx: [number, number, number, number] | null = p1.bbox_px ? [...p1.bbox_px] : null;
  if (canBlend && p1.bbox_px && p2!.bbox_px) {
    const dBox = Math.hypot(p2!.bbox_px[0] - p1.bbox_px[0], p2!.bbox_px[1] - p1.bbox_px[1]);
    if (dBox <= maxJumpPx) {
      bboxPx = [
        lerp(p1.bbox_px[0], p2!.bbox_px[0], alpha),
        lerp(p1.bbox_px[1], p2!.bbox_px[1], alpha),
        lerp(p1.bbox_px[2], p2!.bbox_px[2], alpha),
        lerp(p1.bbox_px[3], p2!.bbox_px[3], alpha),
      ];
    }
  }

  let posePx: Array<[number, number] | null> | null = null;
  if (p1.pose_px && p1.pose_px.length === 13) {
    if (canBlend && p2!.pose_px && p2!.pose_px.length === 13) {
      posePx = p1.pose_px.map((j1, idx) => {
        const j2 = p2!.pose_px![idx];
        if (j1 && j2 && Math.hypot(j2[0] - j1[0], j2[1] - j1[1]) <= maxJumpPx) {
          return [lerp(j1[0], j2[0], alpha), lerp(j1[1], j2[1], alpha)];
        }
        return j1 ? [j1[0], j1[1]] : null;
      });
    } else {
      posePx = p1.pose_px.map((j1) => (j1 ? [j1[0], j1[1]] : null));
    }
  }

  let footCourtM: [number, number] | null = p1.foot_court_m ? [p1.foot_court_m[0], p1.foot_court_m[1]] : null;
  if (canBlend && p1.foot_court_m && p2!.foot_court_m) {
    if (Math.hypot(p2!.foot_court_m[0] - p1.foot_court_m[0], p2!.foot_court_m[1] - p1.foot_court_m[1]) < 1.2) {
      footCourtM = [lerp(p1.foot_court_m[0], p2!.foot_court_m[0], alpha), lerp(p1.foot_court_m[1], p2!.foot_court_m[1], alpha)];
    }
  }

  return {
    footPx,
    bboxPx,
    posePx,
    footCourtM,
    vxPx,
    vyPx,
    speedPx: Math.hypot(vxPx, vyPx),
    distCumM: p1.dist_cum_m ?? null,
    kcalCum: p1.kcal_cum ?? null,
    speedMps: p1.speed_mps ?? null,
    energy: p1.energy,
    conf: p1.conf,
  };
}
