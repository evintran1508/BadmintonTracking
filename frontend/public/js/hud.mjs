import { projectFootRingPx } from "/src/lib/projection.mjs";

export function formatRallyClock(sec) {
  const mins = Math.floor(sec / 60);
  const rem = Math.max(0, sec - mins * 60);
  const sInt = Math.floor(rem);
  const cs = Math.floor((rem - sInt) * 100);
  return `${String(mins).padStart(2, "0")}:${String(sInt).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
}

export function drawRoundedPanel(ctx, x, y, w, h, r, fill, stroke, lineW = 1) {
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

const SHOT_LABELS = {
  Smash: "SMASH",
  Drive: "DRIVE",
  Clear: "CLEAR",
  Drop: "DROP",
  Net: "NET",
  Serve: "SERVE",
};

// Persistent visual height & tag position cache per player to prevent head-tag jumping on 1-frame occlusions
const _playerVisualCache = {};

function drawComicStarburst(ctx, cx, cy, outerR, innerR, points, fillStyle, strokeStyle, lineWidth) {
  ctx.beginPath();
  const step = Math.PI / points;
  for (let i = 0; i < points * 2; i++) {
    const r = i % 2 === 0 ? outerR : innerR;
    // Slight deterministic asymmetry for authentic comic-book feel
    const jitter = i % 2 === 0 ? (i % 4 === 0 ? 1.08 : 0.94) : (i % 3 === 0 ? 0.88 : 1.04);
    const angle = i * step - Math.PI / 2;
    const x = cx + Math.cos(angle) * r * jitter;
    const y = cy + Math.sin(angle) * r * jitter * 0.62;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  if (fillStyle) {
    ctx.fillStyle = fillStyle;
    ctx.fill();
  }
  if (strokeStyle) {
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = "round";
    ctx.stroke();
  }
}

/**
 * Render broadcast HUD onto the overlay canvas:
 * - Yellow glowing shuttle trajectory & reticle
 * - Comic/anime animated "SMASH!" burst on Smash shots
 * - Stabilized player head tags & perspective foot rings
 */
export function renderHudFrame(ctx, matchData, frameIdx, layerState, scoreState, canvasW, canvasH) {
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

  const drawn = {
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

  const BG_PANEL = "rgba(9, 9, 11, 0.80)";
  const BORDER_SUBTLE = "rgba(255, 255, 255, 0.14)";
  const TEXT_MAIN = "#fafafa";
  const TEXT_MUTED = "#a1a1aa";
  const SHUTTLE_YELLOW = "#facc15";
  const SHUTTLE_CORE = "#fef08a";

  const playerMap = Object.fromEntries((matchData.players || []).map((p) => [p.id, p]));
  const activeRally =
    (matchData.rallies || []).find((r) => idx >= r.start_frame && idx <= r.end_frame) ||
    (matchData.rallies && matchData.rallies[0]) || { id: 1, start_frame: 0, end_frame: total - 1 };
  const pastShots = (matchData.shots || []).filter((s) => s.frame <= idx);
  const lastShot = pastShots.length ? pastShots[pastShots.length - 1] : (matchData.shots && matchData.shots[0]);
  const isRecentShot = lastShot && Math.abs(idx - lastShot.frame) <= Math.round(fps * 0.9);
  const isSmashActive =
    lastShot &&
    (lastShot.shot_type === "Smash" || (lastShot.speed_kmh && lastShot.speed_kmh >= 100)) &&
    idx >= lastShot.frame &&
    idx - lastShot.frame <= Math.round(fps * 1.15);

  // 1. TOP-LEFT: TELEMETRY CARD (SPEED + SHOT TYPE)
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
      6 * u,
      BG_PANEL,
      isSmashActive ? "rgba(250, 204, 21, 0.65)" : BORDER_SUBTLE,
      isSmashActive ? 1.5 : 1
    );
    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.round(8.5 * u)}px "Inter", sans-serif`;
    ctx.fillText("TỐC ĐỘ CẦU", padX + 10 * u, topY + 14 * u);

    const hasSpeed = lastShot && lastShot.speed_kmh !== null && lastShot.speed_kmh !== undefined;
    if (hasSpeed) {
      const spdTxt = String(Math.round(lastShot.speed_kmh));
      ctx.fillStyle = isSmashActive ? SHUTTLE_YELLOW : TEXT_MAIN;
      ctx.font = `700 ${Math.round(24 * u)}px "Barlow Condensed", sans-serif`;
      ctx.fillText(spdTxt, padX + 10 * u, topY + 41 * u);
      const sw = ctx.measureText(spdTxt).width;
      ctx.fillStyle = TEXT_MUTED;
      ctx.font = `500 ${Math.round(10 * u)}px "Inter", sans-serif`;
      ctx.fillText("km/h", padX + 14 * u + sw, topY + 41 * u);
    } else {
      ctx.fillStyle = TEXT_MUTED;
      ctx.font = `500 ${Math.round(11 * u)}px "Inter", sans-serif`;
      ctx.fillText("Chưa đo được", padX + 10 * u, topY + 36 * u);
    }
    drawn.shotSpeed = true;
    drawn.shuttleSpeed = true;

    const c2Y = topY + card1H + gap;
    drawRoundedPanel(ctx, padX, c2Y, cardW, card2H, 6 * u, BG_PANEL, BORDER_SUBTLE, 1);
    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.round(8.5 * u)}px "Inter", sans-serif`;
    ctx.fillText("LOẠI CÚ ĐÁNH", padX + 10 * u, c2Y + 13 * u);

    const sTypeRaw = lastShot?.shot_type || "Drive";
    const sTypeLabel = SHOT_LABELS[sTypeRaw] || "DRIVE";
    const hitter = lastShot ? playerMap[lastShot.player_id] : null;
    const hitterName = hitter ? hitter.name : "—";

    ctx.fillStyle = sTypeRaw === "Smash" ? SHUTTLE_YELLOW : TEXT_MAIN;
    ctx.font = `700 ${Math.round(16 * u)}px "Barlow Condensed", sans-serif`;
    ctx.fillText(sTypeLabel, padX + 10 * u, c2Y + 31 * u);

    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `500 ${Math.round(9 * u)}px "Inter", sans-serif`;
    ctx.fillText(`${hitterName} · #${pastShots.length || 1}`, padX + 10 * u, c2Y + 43 * u);
    drawn.shotType = true;

    // 2. TOP-CENTER: SCOREBOARD PILL
    if (scoreState) {
      const pillW = Math.round(164 * u);
      const pillH = Math.round(28 * u);
      const pillX = Math.round((cw - pillW) / 2);
      const pillY = topY;
      drawRoundedPanel(ctx, pillX, pillY, pillW, pillH, 6 * u, BG_PANEL, BORDER_SUBTLE, 1);

      ctx.font = `600 ${Math.round(10 * u)}px "Inter", sans-serif`;
      ctx.fillStyle = scoreState.serving === "A" ? TEXT_MAIN : TEXT_MUTED;
      ctx.fillText("ĐỘI A", pillX + 12 * u, pillY + 18 * u);

      const scoreTxt = `${scoreState.teamA}  —  ${scoreState.teamB}`;
      ctx.font = `700 ${Math.round(14 * u)}px "Barlow Condensed", sans-serif`;
      ctx.fillStyle = TEXT_MAIN;
      const stw = ctx.measureText(scoreTxt).width;
      ctx.fillText(scoreTxt, pillX + (pillW - stw) / 2, pillY + 18.5 * u);

      ctx.font = `600 ${Math.round(10 * u)}px "Inter", sans-serif`;
      ctx.fillStyle = scoreState.serving === "B" ? TEXT_MAIN : TEXT_MUTED;
      const bLabel = "ĐỘI B";
      const btw = ctx.measureText(bLabel).width;
      ctx.fillText(bLabel, pillX + pillW - btw - 12 * u, pillY + 18 * u);
      drawn.scoreBoard = true;
    }

    // 3. TOP-RIGHT: RALLY & SHOT COUNTER
    const rBoxW = Math.round(88 * u);
    const rBoxH = Math.round(54 * u);
    const rBoxX = cw - padX - rBoxW;
    drawRoundedPanel(ctx, rBoxX, topY, rBoxW, rBoxH, 6 * u, BG_PANEL, BORDER_SUBTLE, 1);

    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.round(8.5 * u)}px "Inter", sans-serif`;
    ctx.fillText("CHẠM CẦU", rBoxX + 10 * u, topY + 14 * u);

    const shotNumStr = String(pastShots.length).padStart(2, "0");
    ctx.fillStyle = TEXT_MAIN;
    ctx.font = `700 ${Math.round(22 * u)}px "Barlow Condensed", sans-serif`;
    ctx.fillText(shotNumStr, rBoxX + 10 * u, topY + 37 * u);

    const rallyElapsed = Math.max(0, (idx - (activeRally.start_frame || 0)) / fps);
    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `500 ${Math.round(8.5 * u)}px "Inter", sans-serif`;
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
      ctx.fillStyle = "rgba(255, 255, 255, 0.06)";
      ctx.fill();
      ctx.strokeStyle = p.color || "#fafafa";
      ctx.lineWidth = Math.max(1.5, 2.0 * u);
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

      const defaultBh = p.team === "A" ? vh * 0.30 : vh * 0.16;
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
      const labelText = p.name;

      ctx.font = `600 ${Math.round(9.5 * u)}px "Inter", sans-serif`;
      const tw = ctx.measureText(labelText).width;
      const tagW = Math.round(tw + 20 * u);
      const tagH = Math.round(19 * u);
      const tagX = Math.max(4, Math.min(cw - tagW - 4, anchorX - tagW / 2));
      const tagY = Math.max(4, headTopY - tagH - 7 * u);

      ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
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
        4 * u,
        "rgba(9, 9, 11, 0.85)",
        isHitterNow ? SHUTTLE_YELLOW : BORDER_SUBTLE,
        isHitterNow ? 1.4 : 1
      );

      ctx.fillStyle = p.color || TEXT_MAIN;
      ctx.beginPath();
      ctx.arc(tagX + 7 * u, tagY + tagH / 2, 2.6 * u, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = isHitterNow && lastShot?.shot_type === "Smash" ? SHUTTLE_YELLOW : TEXT_MAIN;
      ctx.fillText(labelText, tagX + 13 * u, tagY + tagH - 5.5 * u);
    }
    drawn.playerTags = true;
    ctx.restore();
  }

  // 6. YELLOW GLOWING SHUTTLECOCK TRAJECTORY & RETICLE + COMIC "SMASH!" POP-UP
  if (layerState.lockOn !== false) {
    if (frame.shuttle?.visible && frame.shuttle.x_px != null) {
      ctx.save();
      const trail = [];
      for (let k = Math.max(0, idx - 14); k <= idx; k++) {
        const sf = matchData.frames[k]?.shuttle;
        if (sf?.visible && sf.x_px != null && sf.y_px != null) {
          trail.push({ x: sf.x_px * sx, y: sf.y_px * sy, k });
        }
      }

      if (trail.length >= 2) {
        // Outer golden-amber glow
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
        }
        // Bright yellow core trajectory
        for (let i = 1; i < trail.length; i++) {
          if (trail[i].k - trail[i - 1].k > 2) continue;
          const dStep = Math.hypot(trail[i].x - trail[i - 1].x, trail[i].y - trail[i - 1].y);
          if (dStep > 130 * u) continue;

          const ratio = i / trail.length;
          ctx.strokeStyle = `rgba(250, 204, 21, ${(0.25 + ratio * 0.75).toFixed(2)})`;
          ctx.lineWidth = (1.2 + ratio * 2.4) * u;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(trail[i - 1].x, trail[i - 1].y);
          ctx.lineTo(trail[i].x, trail[i].y);
          ctx.stroke();
        }
      }

      const bx = frame.shuttle.x_px * sx;
      const by = frame.shuttle.y_px * sy;
      const r = Math.round(9.5 * u);

      // Outer yellow reticle ring
      ctx.strokeStyle = SHUTTLE_YELLOW;
      ctx.lineWidth = 1.8 * u;
      ctx.beginPath();
      ctx.arc(bx, by, r, 0, Math.PI * 2);
      ctx.stroke();

      // Inner bright yellow core dot
      ctx.fillStyle = SHUTTLE_CORE;
      ctx.beginPath();
      ctx.arc(bx, by, 2.5 * u, 0, Math.PI * 2);
      ctx.fill();

      if (lastShot?.speed_kmh && !isSmashActive) {
        const spdBadge = `${Math.round(lastShot.speed_kmh)} km/h`;
        ctx.font = `700 ${Math.round(9.5 * u)}px "Inter", sans-serif`;
        const bw = ctx.measureText(spdBadge).width + 10 * u;
        const bh = 16 * u;
        const lx = Math.min(cw - bw - 6, bx + r + 5 * u);
        const ly = Math.max(6, by - bh / 2);
        drawRoundedPanel(ctx, lx, ly, bw, bh, 3 * u, BG_PANEL, "rgba(250, 204, 21, 0.75)", 1.2);
        ctx.fillStyle = SHUTTLE_YELLOW;
        ctx.fillText(spdBadge, lx + 5 * u, ly + 11.5 * u);
      }

      drawn.lockOn = true;
      ctx.restore();
    }

    // PURE CARTOON ANIMATED "SMASH!" TEXT
    if (isSmashActive) {
      ctx.save();
      const ageFrames = Math.max(0, idx - lastShot.frame);
      const maxSmashFrames = Math.max(12, Math.round(fps * 1.15));
      const prog = Math.min(1, ageFrames / maxSmashFrames);

      // Elastic pop-in scale + smooth fade-out
      let scale = 1.0;
      if (prog < 0.14) {
        scale = 0.45 + (prog / 0.14) * 0.85;
      } else if (prog < 0.28) {
        scale = 1.3 - ((prog - 0.14) / 0.14) * 0.3;
      } else {
        scale = 1.0 + Math.sin(prog * Math.PI * 4) * 0.04;
      }
      const alpha = prog > 0.76 ? Math.max(0, (1 - prog) / 0.24) : 1.0;
      ctx.globalAlpha = alpha;

      // Anchor comic text above smash hit impact point
      const hitSf = matchData.frames[lastShot.frame]?.shuttle;
      const burstX = hitSf?.x_px ? Math.max(cw * 0.22, Math.min(cw * 0.78, hitSf.x_px * sx)) : cw * 0.5;
      const burstY = hitSf?.y_px ? Math.max(60 * u, Math.min(ch * 0.42, hitSf.y_px * sy - 52 * u)) : ch * 0.22;

      ctx.translate(burstX, burstY);
      ctx.scale(scale, scale);
      ctx.rotate(-0.06); // Dynamic comic tilt

      const smashFontPx = Math.round(44 * u);
      ctx.font = `900 italic ${smashFontPx}px "Barlow Condensed", "Impact", sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      // 1. Deep cartoon drop-shadow / 3D block
      ctx.fillStyle = "#09090b";
      ctx.fillText("SMASH!", 4.5 * u, 4.5 * u);
      ctx.fillText("SMASH!", 3.0 * u, 3.0 * u);

      // 2. Thick black comic outline
      ctx.lineWidth = 6.5 * u;
      ctx.strokeStyle = "#09090b";
      ctx.lineJoin = "miter";
      ctx.miterLimit = 3;
      ctx.strokeText("SMASH!", 0, 0);

      // 3. Vibrant red-orange cartoon shadow edge
      ctx.lineWidth = 2.8 * u;
      ctx.strokeStyle = "#dc2626";
      ctx.strokeText("SMASH!", 0, 0);

      // 4. Bright cartoon yellow main fill
      ctx.fillStyle = "#facc15";
      ctx.fillText("SMASH!", 0, 0);

      // 5. White cartoon specular sheen highlight on upper edge
      ctx.save();
      ctx.beginPath();
      ctx.rect(-100 * u, -30 * u, 200 * u, 16 * u);
      ctx.clip();
      ctx.fillStyle = "rgba(255, 255, 255, 0.45)";
      ctx.fillText("SMASH!", 0, 0);
      ctx.restore();

      drawn.smashEffect = true;
      ctx.restore();
    }
  }

  const isMobileStage = cw <= 420 && ch >= 750;
  const bottomPad = isMobileStage ? 178 : Math.round(12 * u);

  // 7. BOTTOM-LEFT: COMPACT TELEMETRY TABLE
  if (layerState.moveTable !== false) {
    ctx.save();
    const players = matchData.players || [];
    const rowH = Math.round(16 * u);
    const boxW = Math.round(172 * u);
    const boxH = Math.round(22 * u + players.length * rowH);
    const boxX = Math.round(12 * u);
    const boxY = ch - bottomPad - boxH;

    drawRoundedPanel(ctx, boxX, boxY, boxW, boxH, 6 * u, BG_PANEL, BORDER_SUBTLE, 1);

    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.round(8.5 * u)}px "Inter", sans-serif`;
    ctx.fillText("DI CHUYỂN & NĂNG LƯỢNG", boxX + 10 * u, boxY + 13 * u);

    players.forEach((p, idxP) => {
      const pf = frame.players?.[p.id] || { dist_cum_m: 0, speed_mps: 0, kcal_cum: 0 };
      const ry = boxY + 27 * u + idxP * rowH;

      ctx.fillStyle = p.color || TEXT_MAIN;
      ctx.beginPath();
      ctx.arc(boxX + 12 * u, ry - 3 * u, 2.5 * u, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = TEXT_MAIN;
      ctx.font = `500 ${Math.round(9.5 * u)}px "Inter", sans-serif`;
      ctx.fillText(p.name, boxX + 19 * u, ry);

      const distVal = `${(pf.dist_cum_m ?? 0).toFixed(1)}m`;
      const kcalVal = `${(pf.kcal_cum ?? 0).toFixed(1)} kcal`;
      ctx.fillStyle = TEXT_MUTED;
      ctx.font = `500 ${Math.round(9 * u)}px "Inter", sans-serif`;
      ctx.fillText(kcalVal, boxX + 76 * u, ry);

      ctx.fillStyle = TEXT_MAIN;
      ctx.font = `600 ${Math.round(9.5 * u)}px "Inter", sans-serif`;
      const dw = ctx.measureText(distVal).width;
      ctx.fillText(distVal, boxX + boxW - dw - 10 * u, ry);
    });

    drawn.moveTable = true;
    drawn.distCalories = true;
    ctx.restore();
  }

  // 8. BOTTOM-RIGHT: 2D MINI-COURT
  if (layerState.courtMap !== false) {
    ctx.save();
    const mapPanelW = Math.round(82 * u);
    const mapPanelH = Math.round(142 * u);
    const mapPanelX = cw - Math.round(12 * u) - mapPanelW;
    const mapPanelY = ch - bottomPad - mapPanelH;

    drawRoundedPanel(ctx, mapPanelX, mapPanelY, mapPanelW, mapPanelH, 6 * u, BG_PANEL, BORDER_SUBTLE, 1);

    ctx.fillStyle = TEXT_MUTED;
    ctx.font = `600 ${Math.round(8 * u)}px "Inter", sans-serif`;
    ctx.fillText("SÂN 2D", mapPanelX + 8 * u, mapPanelY + 12 * u);

    const cPad = Math.round(8 * u);
    const cX = mapPanelX + cPad;
    const cY = mapPanelY + Math.round(18 * u);
    const cW = mapPanelW - cPad * 2;
    const cH = mapPanelH - Math.round(26 * u);

    ctx.fillStyle = "rgba(24, 24, 28, 0.9)";
    ctx.fillRect(cX, cY, cW, cH);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.32)";
    ctx.lineWidth = 1;
    ctx.strokeRect(cX, cY, cW, cH);

    const netY = cY + cH * 0.5;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.65)";
    ctx.beginPath();
    ctx.moveTo(cX, netY);
    ctx.lineTo(cX + cW, netY);
    ctx.stroke();

    const shortOff = (1.98 / 13.4) * cH;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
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
      const pf = frame.players?.[p.id];
      if (pf?.foot_court_m) {
        const px = cX + Math.max(0, Math.min(1, pf.foot_court_m[0] / courtWidthM)) * cW;
        const py = cY + Math.max(0, Math.min(1, pf.foot_court_m[1] / courtLengthM)) * cH;
        ctx.beginPath();
        ctx.arc(px, py, 3.2 * u, 0, Math.PI * 2);
        ctx.fillStyle = p.color || TEXT_MAIN;
        ctx.fill();
        ctx.strokeStyle = "#09090b";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    drawn.courtMap = true;
    ctx.restore();
  }

  return { frameIdx: idx, t: frame.t, drawn };
}
