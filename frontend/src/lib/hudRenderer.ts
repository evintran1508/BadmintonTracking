import type { MatchDocument } from "../types/match";
import { buildPlayerColorMap } from "./matchAnalytics";
import { projectFootRingPx } from "./projection";
import type { ScoreState } from "./scoreManager";

export interface HudLayerState {
  topBar: boolean;
  footRings: boolean;
  playerTags: boolean;
  lockOn: boolean;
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

const SHOT_META: Record<string, { label: string; color: string }> = {
  Smash: { label: "SMASH", color: "#FACC15" },
  Net: { label: "NET SHOT", color: "#38BDF8" },
  Drop: { label: "DROP SHOT", color: "#C084FC" },
  Drive: { label: "DRIVE", color: "#60A5FA" },
  Clear: { label: "CLEAR", color: "#34D399" },
  Lift: { label: "LIFT", color: "#2DD4BF" },
  Serve: { label: "SERVE", color: "#FDE047" },
};

function projectImgToCourtPx(H: number[], xPx: number, yPx: number): [number, number] | null {
  if (!H || H.length !== 9) return null;
  const w = H[6] * xPx + H[7] * yPx + H[8];
  if (Math.abs(w) < 1e-6) return null;
  return [(H[0] * xPx + H[1] * yPx + H[2]) / w, (H[3] * xPx + H[4] * yPx + H[5]) / w];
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
  const u = Math.max(0.75, Math.min(cw / 854, ch / 480));
  ctx.clearRect(0, 0, cw, ch);

  const startFrame = matchData.video?.start_frame || 0;
  const endFrame = startFrame + Math.max(0, (matchData.frames?.length || 1) - 1);
  const fps = matchData.video?.fps || 30;
  const BG_PANEL = "rgba(15, 23, 42, 0.80)";
  const BORDER_SUBTLE = "rgba(255, 255, 255, 0.22)";

  if (layerState.topBar !== false) {
    const msg = `Ngoài phạm vi đã phân tích (#${startFrame}–#${endFrame} · ${(startFrame / fps).toFixed(1)}s–${(endFrame / fps).toFixed(1)}s)`;
    ctx.save();
    ctx.font = `600 ${Math.round(10 * u)}px "Be Vietnam Pro", sans-serif`;
    const mw = Math.min(cw - 24, ctx.measureText(msg).width + 24 * u);
    const mx = Math.round((cw - mw) / 2);
    const my = Math.round(12 * u);
    drawRoundedPanel(ctx, mx, my, mw, Math.round(24 * u), 8 * u, BG_PANEL, "rgba(250, 204, 21, 0.55)", 1.2);
    ctx.fillStyle = "#FEF08A";
    ctx.fillText(msg, mx + 12 * u, my + 16 * u);
    if (scoreState) {
      const sTxt = `ĐỘI A  ${scoreState.teamA} — ${scoreState.teamB}  ĐỘI B`;
      const sw = Math.round(ctx.measureText(sTxt).width + 24 * u);
      const sx = Math.round((cw - sw) / 2);
      const sy = my + Math.round(30 * u);
      drawRoundedPanel(ctx, sx, sy, sw, Math.round(22 * u), 6 * u, BG_PANEL, BORDER_SUBTLE, 1);
      ctx.fillStyle = "#F8FAFC";
      ctx.fillText(sTxt, sx + 12 * u, sy + 14.5 * u);
    }
    ctx.restore();
  }

  // Keep static SÂN 2D court grid visible so map overlay does not vanish when scrubbing past clip window
  if (layerState.courtMap !== false && videoFrameIdx >= 0) {
    const isMobileStage = cw <= 420 && ch >= 750;
    const bottomPad = isMobileStage ? 132 : Math.round(12 * u);
    const mapPanelW = Math.round(82 * u);
    const mapPanelH = Math.round(142 * u);
    const mapPanelX = cw - Math.round(12 * u) - mapPanelW;
    const mapPanelY = ch - bottomPad - mapPanelH;
    ctx.save();
    drawRoundedPanel(ctx, mapPanelX, mapPanelY, mapPanelW, mapPanelH, 8 * u, BG_PANEL, BORDER_SUBTLE, 1);
    ctx.fillStyle = "#CBD5E1";
    ctx.font = `600 ${Math.round(8 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.fillText("SÂN 2D", mapPanelX + 8 * u, mapPanelY + 12 * u);
    const cPad = Math.round(8 * u);
    const cX = mapPanelX + cPad;
    const cY = mapPanelY + Math.round(18 * u);
    const cW = mapPanelW - cPad * 2;
    const cH = mapPanelH - Math.round(26 * u);
    ctx.fillStyle = "rgba(6, 78, 59, 0.55)";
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

const _playerVisualCache: Record<string, { bh: number; x: number; fy: number; frameIdx: number }> = {};

export function renderHudFrame(
  ctx: CanvasRenderingContext2D,
  matchData: MatchDocument,
  frameIdx: number,
  layerState: Partial<HudLayerState>,
  scoreState: ScoreState | null,
  canvasW: number,
  canvasH: number
): HudRenderStats | null {
  if (!matchData || !matchData.frames?.length) return null;
  const total = matchData.frames.length;
  const idx = Math.max(0, Math.min(total - 1, frameIdx));
  const frame = matchData.frames[idx];
  const fps = matchData.video?.fps || 30.0;

  const cw = canvasW;
  const ch = canvasH;
  const vw = matchData.video?.width || 1280;
  const vh = matchData.video?.height || 720;
  const sx = cw / vw;
  const sy = ch / vh;
  const u = Math.max(0.75, Math.min(cw / 854, ch / 480));

  ctx.clearRect(0, 0, cw, ch);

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
    moveTable: false,
    distCalories: false,
    courtMap: false,
    smashEffect: false,
  };

  const BG_PANEL = "rgba(15, 23, 42, 0.82)";
  const BORDER_SUBTLE = "rgba(255, 255, 255, 0.18)";
  const TEXT_MAIN = "#F8FAFC";
  const TEXT_MUTED = "#CBD5E1";
  const SHUTTLE_YELLOW = "#FACC15";
  const SHUTTLE_CORE = "#FEF08A";

  const playerColorMap = buildPlayerColorMap(matchData.players || []);
  const playerMap = Object.fromEntries(
    (matchData.players || []).map((p) => [p.id, { ...p, color: playerColorMap[p.id] || p.color }])
  );
  const activeRally =
    (matchData.rallies || []).find((r) => idx >= r.start_frame && idx <= r.end_frame) ||
    (matchData.rallies && matchData.rallies[0]) || { id: 1, start_frame: 0, end_frame: total - 1 };
  const pastShots = (matchData.shots || []).filter((s) => s.frame <= idx);
  const lastShot = pastShots.length ? pastShots[pastShots.length - 1] : matchData.shots?.[0];
  const isRecentShot = Boolean(lastShot && idx >= lastShot.frame && idx - lastShot.frame <= Math.round(fps * 1.0));
  const isSmashActive = Boolean(
    lastShot &&
      lastShot.shot_type === "Smash" &&
      idx >= lastShot.frame &&
      idx - lastShot.frame <= Math.round(fps * 1.15)
  );

  // 1. TOP-LEFT TELEMETRY CARD
  if (layerState.topBar !== false) {
    ctx.save();
    const padX = Math.round(12 * u);
    const topY = Math.round(12 * u);
    const cardW = Math.round(142 * u);
    const card1H = Math.round(54 * u);
    const card2H = Math.round(48 * u);
    const gap = Math.round(6 * u);

    drawRoundedPanel(
      ctx,
      padX,
      topY,
      cardW,
      card1H,
      8 * u,
      BG_PANEL,
      isSmashActive ? "rgba(250, 204, 21, 0.75)" : BORDER_SUBTLE,
      isSmashActive ? 1.5 : 1
    );
    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.round(8.5 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.fillText("TỐC ĐỘ CẦU", padX + 10 * u, topY + 14 * u);

    const hasSpeed = lastShot && lastShot.speed_kmh !== null && lastShot.speed_kmh !== undefined;
    if (hasSpeed && lastShot.speed_kmh !== null) {
      const spdTxt = String(Math.round(lastShot.speed_kmh));
      ctx.fillStyle = isSmashActive ? SHUTTLE_YELLOW : TEXT_MAIN;
      ctx.font = `700 ${Math.round(24 * u)}px "Barlow Condensed", sans-serif`;
      ctx.fillText(spdTxt, padX + 10 * u, topY + 41 * u);
      const sw = ctx.measureText(spdTxt).width;
      ctx.fillStyle = TEXT_MUTED;
      ctx.font = `500 ${Math.round(10 * u)}px "Be Vietnam Pro", sans-serif`;
      ctx.fillText("km/h", padX + 14 * u + sw, topY + 41 * u);
    } else {
      ctx.fillStyle = TEXT_MUTED;
      ctx.font = `500 ${Math.round(11 * u)}px "Be Vietnam Pro", sans-serif`;
      ctx.fillText("Chưa đo được", padX + 10 * u, topY + 36 * u);
    }
    drawn.shotSpeed = true;
    drawn.shuttleSpeed = true;

    const c2Y = topY + card1H + gap;
    drawRoundedPanel(ctx, padX, c2Y, cardW, card2H, 8 * u, BG_PANEL, BORDER_SUBTLE, 1);
    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.round(8.5 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.fillText("LOẠI CÚ ĐÁNH", padX + 10 * u, c2Y + 13 * u);

    const sTypeRaw = lastShot?.shot_type || "Drive";
    const sMeta = SHOT_META[sTypeRaw] || SHOT_META.Drive;
    const hitter = lastShot ? playerMap[lastShot.player_id] : null;
    const hitterName = hitter ? hitter.name : "—";

    ctx.fillStyle = sMeta.color;
    ctx.font = `700 ${Math.round(16 * u)}px "Barlow Condensed", sans-serif`;
    ctx.fillText(sMeta.label, padX + 10 * u, c2Y + 31 * u);

    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `500 ${Math.round(9 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.fillText(`${hitterName} · #${pastShots.length || 1}`, padX + 10 * u, c2Y + 43 * u);
    drawn.shotType = true;

    // 2. TOP-CENTER SCOREBOARD PILL
    if (scoreState) {
      const pillW = Math.round(164 * u);
      const pillH = Math.round(28 * u);
      const pillX = Math.round((cw - pillW) / 2);
      const pillY = topY;
      drawRoundedPanel(ctx, pillX, pillY, pillW, pillH, 8 * u, BG_PANEL, BORDER_SUBTLE, 1);

      ctx.font = `600 ${Math.round(10 * u)}px "Be Vietnam Pro", sans-serif`;
      ctx.fillStyle = scoreState.serving === "A" ? "#60A5FA" : TEXT_MUTED;
      ctx.fillText("ĐỘI A", pillX + 12 * u, pillY + 18 * u);

      const scoreTxt = `${scoreState.teamA}  —  ${scoreState.teamB}`;
      ctx.font = `700 ${Math.round(14 * u)}px "Barlow Condensed", sans-serif`;
      ctx.fillStyle = TEXT_MAIN;
      const stw = ctx.measureText(scoreTxt).width;
      ctx.fillText(scoreTxt, pillX + (pillW - stw) / 2, pillY + 18.5 * u);

      ctx.font = `600 ${Math.round(10 * u)}px "Be Vietnam Pro", sans-serif`;
      ctx.fillStyle = scoreState.serving === "B" ? "#F472B6" : TEXT_MUTED;
      const bLabel = "ĐỘI B";
      const btw = ctx.measureText(bLabel).width;
      ctx.fillText(bLabel, pillX + pillW - btw - 12 * u, pillY + 18 * u);
      drawn.scoreBoard = true;
    }

    // 3. TOP-RIGHT RALLY & SHOT COUNTER
    const rBoxW = Math.round(88 * u);
    const rBoxH = Math.round(54 * u);
    const rBoxX = cw - padX - rBoxW;
    drawRoundedPanel(ctx, rBoxX, topY, rBoxW, rBoxH, 8 * u, BG_PANEL, BORDER_SUBTLE, 1);

    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.round(8.5 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.fillText("CHẠM CẦU", rBoxX + 10 * u, topY + 14 * u);

    const shotNumStr = String(pastShots.length).padStart(2, "0");
    ctx.fillStyle = "#34D399";
    ctx.font = `700 ${Math.round(22 * u)}px "Barlow Condensed", sans-serif`;
    ctx.fillText(shotNumStr, rBoxX + 10 * u, topY + 37 * u);

    const rallyElapsed = Math.max(0, (idx - (activeRally.start_frame || 0)) / fps);
    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `500 ${Math.round(8.5 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.fillText(`Pha ${activeRally.id || 1} · ${rallyElapsed.toFixed(1)}s`, rBoxX + 10 * u, topY + 49 * u);

    drawn.rallyCount = true;
    drawn.shotNo = true;
    drawn.rallyTime = true;
    ctx.restore();
  }

  // 4. PERSPECTIVE FOOT RINGS
  if (layerState.footRings !== false && matchData.court?.homography_img_to_court) {
    ctx.save();
    for (const p of matchData.players || []) {
      const pf = frame.players?.[p.id];
      if (!pf || !pf.foot_court_m || (pf.conf !== undefined && pf.conf <= 0.1)) continue;
      const ringPts = projectFootRingPx(
        matchData.court.homography_img_to_court,
        pf.foot_court_m[0],
        pf.foot_court_m[1],
        0.44,
        24
      );
      ctx.beginPath();
      ringPts.forEach(([x, y], i) => {
        if (i === 0) ctx.moveTo(x * sx, y * sy);
        else ctx.lineTo(x * sx, y * sy);
      });
      ctx.closePath();
      const pColor = playerColorMap[p.id] || p.color || "#34D399";
      ctx.fillStyle = "rgba(15, 23, 42, 0.14)";
      ctx.fill();
      ctx.strokeStyle = pColor;
      ctx.lineWidth = Math.max(1.8, 2.2 * u);
      ctx.stroke();
    }
    drawn.footRings = true;
    ctx.restore();
  }

  // 5. STABILIZED HEAD NAME TAGS
  if (layerState.playerTags !== false) {
    ctx.save();
    for (const p of matchData.players || []) {
      const pf = frame.players?.[p.id];
      if (!pf || !pf.foot_px || (pf.conf !== undefined && pf.conf <= 0.1)) continue;

      const defaultBh = p.team === "A" ? vh * 0.3 : vh * 0.16;
      let rawBh = defaultBh;
      let rawAnchorX = pf.foot_px[0];
      if (pf.bbox_px && pf.bbox_px.length === 4) {
        rawBh = Math.max(defaultBh * 0.65, pf.bbox_px[3] - pf.bbox_px[1]);
        rawAnchorX = (pf.bbox_px[0] + pf.bbox_px[2]) * 0.5;
      } else if (_playerVisualCache[p.id]?.bh) {
        rawBh = _playerVisualCache[p.id].bh;
      }

      const prevCache = _playerVisualCache[p.id];
      const isContinuous = prevCache && Math.abs(idx - prevCache.frameIdx) <= 3;
      const smoothBh = isContinuous ? 0.75 * prevCache.bh + 0.25 * rawBh : rawBh;
      const smoothX = isContinuous ? 0.45 * prevCache.x + 0.55 * rawAnchorX : rawAnchorX;
      const smoothFootY = isContinuous ? 0.45 * prevCache.fy + 0.55 * pf.foot_px[1] : pf.foot_px[1];
      _playerVisualCache[p.id] = { bh: smoothBh, x: smoothX, fy: smoothFootY, frameIdx: idx };

      const anchorX = smoothX * sx;
      const headTopY = (smoothFootY - smoothBh) * sy;

      const isHitterNow = isRecentShot && lastShot?.player_id === p.id;
      const activeShotMeta = lastShot ? SHOT_META[lastShot.shot_type || "Drive"] || SHOT_META.Drive : null;
      const labelText = isHitterNow && activeShotMeta ? `${p.name} · ${activeShotMeta.label}` : p.name;
      const pColor = playerColorMap[p.id] || p.color || TEXT_MAIN;

      ctx.font = `600 ${Math.round(9.5 * u)}px "Be Vietnam Pro", sans-serif`;
      const tw = ctx.measureText(labelText).width;
      const tagW = Math.round(tw + 20 * u);
      const tagH = Math.round(19 * u);
      const tagX = Math.max(4, Math.min(cw - tagW - 4, anchorX - tagW / 2));
      const tagY = Math.max(4, headTopY - tagH - 7 * u);

      ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(anchorX, tagY + tagH);
      ctx.lineTo(anchorX, Math.max(tagY + tagH, headTopY - 2 * u));
      ctx.stroke();

      drawRoundedPanel(
        ctx,
        tagX,
        tagY,
        tagW,
        tagH,
        5 * u,
        "rgba(15, 23, 42, 0.90)",
        isHitterNow && activeShotMeta ? activeShotMeta.color : BORDER_SUBTLE,
        isHitterNow ? 1.6 : 1
      );

      ctx.fillStyle = pColor;
      ctx.beginPath();
      ctx.arc(tagX + 7 * u, tagY + tagH / 2, 2.8 * u, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = isHitterNow && activeShotMeta ? activeShotMeta.color : TEXT_MAIN;
      ctx.fillText(labelText, tagX + 13 * u, tagY + tagH - 5.5 * u);
    }
    drawn.playerTags = true;
    ctx.restore();
  }

  // 6. SHUTTLECOCK RETICLE & YELLOW TRAIL + SMASH TEXT
  if (layerState.lockOn !== false) {
    if (frame.shuttle?.visible && frame.shuttle.x_px != null && frame.shuttle.y_px != null) {
      ctx.save();
      const trail: Array<{ x: number; y: number; k: number }> = [];
      for (let k = Math.max(0, idx - 14); k <= idx; k++) {
        const sf = matchData.frames[k]?.shuttle;
        if (sf?.visible && sf.x_px != null && sf.y_px != null) {
          trail.push({ x: sf.x_px * sx, y: sf.y_px * sy, k });
        }
      }

      if (trail.length >= 2) {
        for (let i = 1; i < trail.length; i++) {
          if (trail[i].k - trail[i - 1].k > 2) continue;
          const dStep = Math.hypot(trail[i].x - trail[i - 1].x, trail[i].y - trail[i - 1].y);
          if (dStep > 130 * u) continue;
          const ratio = i / trail.length;
          ctx.strokeStyle = `rgba(245, 158, 11, ${(ratio * 0.45).toFixed(2)})`;
          ctx.lineWidth = (2.5 + ratio * 5.0) * u;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(trail[i - 1].x, trail[i - 1].y);
          ctx.lineTo(trail[i].x, trail[i].y);
          ctx.stroke();

          ctx.strokeStyle = `rgba(250, 204, 21, ${(0.25 + ratio * 0.75).toFixed(2)})`;
          ctx.lineWidth = (1.2 + ratio * 2.4) * u;
          ctx.beginPath();
          ctx.moveTo(trail[i - 1].x, trail[i - 1].y);
          ctx.lineTo(trail[i].x, trail[i].y);
          ctx.stroke();
        }
      }

      const bx = frame.shuttle.x_px * sx;
      const by = frame.shuttle.y_px * sy;
      const r = Math.round(9.5 * u);

      ctx.strokeStyle = SHUTTLE_YELLOW;
      ctx.lineWidth = 1.8 * u;
      ctx.beginPath();
      ctx.arc(bx, by, r, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = SHUTTLE_CORE;
      ctx.beginPath();
      ctx.arc(bx, by, 2.5 * u, 0, Math.PI * 2);
      ctx.fill();

      if (lastShot?.speed_kmh && !isSmashActive) {
        const spdBadge = `${Math.round(lastShot.speed_kmh)} km/h`;
        ctx.font = `700 ${Math.round(9.5 * u)}px "Be Vietnam Pro", sans-serif`;
        const bw = ctx.measureText(spdBadge).width + 10 * u;
        const bh = 16 * u;
        const lx = Math.min(cw - bw - 6, bx + r + 5 * u);
        const ly = Math.max(6, by - bh / 2);
        drawRoundedPanel(ctx, lx, ly, bw, bh, 4 * u, BG_PANEL, "rgba(250, 204, 21, 0.8)", 1.2);
        ctx.fillStyle = SHUTTLE_YELLOW;
        ctx.fillText(spdBadge, lx + 5 * u, ly + 11.5 * u);
      }

      drawn.lockOn = true;
      ctx.restore();
    }

    if (isSmashActive && lastShot) {
      ctx.save();
      const ageFrames = Math.max(0, idx - lastShot.frame);
      const maxSmashFrames = Math.max(12, Math.round(fps * 1.15));
      const prog = Math.min(1, ageFrames / maxSmashFrames);

      let scale = 1.0;
      if (prog < 0.14) scale = 0.45 + (prog / 0.14) * 0.85;
      else if (prog < 0.28) scale = 1.3 - ((prog - 0.14) / 0.14) * 0.3;
      else scale = 1.0 + Math.sin(prog * Math.PI * 4) * 0.04;

      ctx.globalAlpha = prog > 0.76 ? Math.max(0, (1 - prog) / 0.24) : 1.0;
      const hitSf = matchData.frames[lastShot.frame]?.shuttle;
      const burstX = hitSf?.x_px ? Math.max(cw * 0.22, Math.min(cw * 0.78, hitSf.x_px * sx)) : cw * 0.5;
      const burstY = hitSf?.y_px ? Math.max(60 * u, Math.min(ch * 0.42, hitSf.y_px * sy - 52 * u)) : ch * 0.22;

      ctx.translate(burstX, burstY);
      ctx.scale(scale, scale);
      ctx.rotate(-0.06);

      ctx.font = `900 italic ${Math.round(44 * u)}px "Barlow Condensed", "Impact", sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = "#0F172A";
      ctx.fillText("SMASH!", 4 * u, 4 * u);
      ctx.lineWidth = 6 * u;
      ctx.strokeStyle = "#0F172A";
      ctx.strokeText("SMASH!", 0, 0);
      ctx.lineWidth = 2.6 * u;
      ctx.strokeStyle = "#F97316";
      ctx.strokeText("SMASH!", 0, 0);
      ctx.fillStyle = "#FACC15";
      ctx.fillText("SMASH!", 0, 0);
      drawn.smashEffect = true;
      ctx.restore();
    }
  }

  const isMobileStage = cw <= 420 && ch >= 750;
  const bottomPad = isMobileStage ? 132 : Math.round(12 * u);

  // 7. BOTTOM-LEFT TELEMETRY TABLE
  if (layerState.moveTable !== false) {
    ctx.save();
    const players = matchData.players || [];
    const rowH = Math.round(16 * u);
    const boxW = Math.round(174 * u);
    const boxH = Math.round(22 * u + players.length * rowH);
    const boxX = Math.round(12 * u);
    const boxY = ch - bottomPad - boxH;

    drawRoundedPanel(ctx, boxX, boxY, boxW, boxH, 8 * u, BG_PANEL, BORDER_SUBTLE, 1);
    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.round(8.5 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.fillText("DI CHUYỂN & NĂNG LƯỢNG", boxX + 10 * u, boxY + 13 * u);

    players.forEach((p, idxP) => {
      const pf = frame.players?.[p.id] || { dist_cum_m: 0, speed_mps: 0, kcal_cum: 0 };
      const ry = boxY + 27 * u + idxP * rowH;

      ctx.fillStyle = playerColorMap[p.id] || p.color || TEXT_MAIN;
      ctx.beginPath();
      ctx.arc(boxX + 12 * u, ry - 3 * u, 2.6 * u, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = TEXT_MAIN;
      ctx.font = `500 ${Math.round(9.5 * u)}px "Be Vietnam Pro", sans-serif`;
      ctx.fillText(p.name, boxX + 19 * u, ry);

      const distVal = `${(pf.dist_cum_m ?? 0).toFixed(1)}m`;
      const kcalVal = `${(pf.kcal_cum ?? 0).toFixed(1)} kcal`;
      ctx.fillStyle = TEXT_MUTED;
      ctx.font = `500 ${Math.round(9 * u)}px "Be Vietnam Pro", sans-serif`;
      ctx.fillText(kcalVal, boxX + 76 * u, ry);

      ctx.fillStyle = TEXT_MAIN;
      ctx.font = `600 ${Math.round(9.5 * u)}px "Be Vietnam Pro", sans-serif`;
      const dw = ctx.measureText(distVal).width;
      ctx.fillText(distVal, boxX + boxW - dw - 10 * u, ry);
    });

    drawn.moveTable = true;
    drawn.distCalories = true;
    ctx.restore();
  }

  // 8. BOTTOM-RIGHT 2D MINI-COURT
  if (layerState.courtMap !== false) {
    ctx.save();
    const mapPanelW = Math.round(82 * u);
    const mapPanelH = Math.round(142 * u);
    const mapPanelX = cw - Math.round(12 * u) - mapPanelW;
    const mapPanelY = ch - bottomPad - mapPanelH;

    drawRoundedPanel(ctx, mapPanelX, mapPanelY, mapPanelW, mapPanelH, 8 * u, BG_PANEL, BORDER_SUBTLE, 1);
    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.round(8 * u)}px "Be Vietnam Pro", sans-serif`;
    ctx.fillText("SÂN 2D", mapPanelX + 8 * u, mapPanelY + 12 * u);

    const cPad = Math.round(8 * u);
    const cX = mapPanelX + cPad;
    const cY = mapPanelY + Math.round(18 * u);
    const cW = mapPanelW - cPad * 2;
    const cH = mapPanelH - Math.round(26 * u);

    ctx.fillStyle = "rgba(6, 78, 59, 0.72)";
    ctx.fillRect(cX, cY, cW, cH);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
    ctx.lineWidth = 1;
    ctx.strokeRect(cX, cY, cW, cH);

    const netY = cY + cH * 0.5;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.75)";
    ctx.beginPath();
    ctx.moveTo(cX, netY);
    ctx.lineTo(cX + cW, netY);
    ctx.stroke();

    const shortOff = (1.98 / 13.4) * cH;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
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

    for (const p of matchData.players || []) {
      const pColor = playerColorMap[p.id] || p.color || TEXT_MAIN;
      // Draw short 12-frame trail per player
      ctx.beginPath();
      let started = false;
      for (let k = Math.max(0, idx - 12); k <= idx; k++) {
        const pfTrail = matchData.frames[k]?.players?.[p.id];
        if (!pfTrail?.foot_court_m) continue;
        const tx = cX + Math.max(0, Math.min(1, pfTrail.foot_court_m[0] / courtWidthM)) * cW;
        const ty = cY + Math.max(0, Math.min(1, pfTrail.foot_court_m[1] / courtLengthM)) * cH;
        if (!started) {
          ctx.moveTo(tx, ty);
          started = true;
        } else {
          ctx.lineTo(tx, ty);
        }
      }
      if (started) {
        ctx.strokeStyle = pColor;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = Math.max(1.2, 1.5 * u);
        ctx.stroke();
        ctx.globalAlpha = 1.0;
      }

      const pf = frame.players?.[p.id];
      if (pf?.foot_court_m) {
        const px = cX + Math.max(0, Math.min(1, pf.foot_court_m[0] / courtWidthM)) * cW;
        const py = cY + Math.max(0, Math.min(1, pf.foot_court_m[1] / courtLengthM)) * cH;
        ctx.beginPath();
        ctx.arc(px, py, 3.6 * u, 0, Math.PI * 2);
        ctx.fillStyle = pColor;
        ctx.fill();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.1;
        ctx.stroke();
      }
    }

    // Plot current shuttle indicator on 2D mini-court if within court ground corridor
    if (frame.shuttle?.visible && frame.shuttle.x_px != null && frame.shuttle.y_px != null && matchData.court?.homography_img_to_court) {
      const sc = projectImgToCourtPx(matchData.court.homography_img_to_court, frame.shuttle.x_px, frame.shuttle.y_px);
      if (sc && sc[0] >= -1.0 && sc[0] <= courtWidthM + 1.0 && sc[1] >= -1.0 && sc[1] <= courtLengthM + 1.0) {
        const sx2d = cX + Math.max(0, Math.min(1, sc[0] / courtWidthM)) * cW;
        const sy2d = cY + Math.max(0, Math.min(1, sc[1] / courtLengthM)) * cH;
        ctx.beginPath();
        ctx.arc(sx2d, sy2d, 2.5 * u, 0, Math.PI * 2);
        ctx.fillStyle = SHUTTLE_YELLOW;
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
