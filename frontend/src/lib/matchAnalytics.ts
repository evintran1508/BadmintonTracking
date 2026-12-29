import type { MatchDocument, PlayerInfo, Rally, Shot } from "../types/match";

export type EndReason = "winner" | "unforced_error" | "forced_error" | "unknown";

export interface SessionEdits {
  title?: string;
  notes?: string;
  played_at?: string;
  player_names?: Record<string, string>;
  rally_overrides?: Record<
    string,
    {
      winner_team?: "A" | "B";
      end_reason?: EndReason;
      set_number?: number;
    }
  >;
  score_override?: { teamA: number; teamB: number };
}

export interface ComputedRallyRow {
  id: number;
  setNumber: number;
  startFrame: number;
  endFrame: number;
  durationSec: number;
  shotCount: number;
  winnerTeam: "A" | "B" | null;
  scoreA: number;
  scoreB: number;
  endReason: EndReason;
  endReasonSource: "manual" | "estimated";
}

export interface PlayerComputedStat {
  id: string;
  name: string;
  team: "A" | "B";
  color: string;
  totalDistanceM: number | null;
  avgSpeedMps: number | null;
  maxSpeedMps: number | null;
  avgSpeedKmh: number | null;
  maxSpeedKmh: number | null;
  kcalTotal: number | null;
  zonesPct: { front: number; mid: number; back: number } | null;
  shotCount: number;
  smashCount: number;
  maxSmashKmh: number | null;
  maxShotKmh: number | null;
  shotTypes: Record<string, number>;
  attackShots: number;
  defenseShots: number;
  attackPct: number | null;
  styleBadge: string;
  styleDesc: string;
}

export interface MatchAnalyticsResult {
  isCalibrated: boolean;
  score: { teamA: number; teamB: number };
  streaks: { maxStreakA: number; maxStreakB: number };
  ralliesCount: number;
  shotsCount: number;
  avgShotsPerRally: number;
  longestRally: ComputedRallyRow | null;
  rallyLengthBuckets: Array<{ bucket: string; count: number }>;
  rallies: ComputedRallyRow[];
  scoreTimeline: Array<{ label: string; teamA: number; teamB: number; frame: number; winner: string }>;
  outcomes: {
    A: { winner: number; unforced_error: number; forced_error: number; unknown: number };
    B: { winner: number; unforced_error: number; forced_error: number; unknown: number };
  };
  smashCount: number;
  smashByTeam: { A: number; B: number };
  maxSmashKmh: number | null;
  avgSmashKmh: number | null;
  smashSpeedSeries: Array<{ idx: number; timeSec: number; speedKmh: number; player: string; team: "A" | "B" }>;
  bestShot: {
    idx: number;
    frame: number;
    timeSec: number;
    playerId: string;
    playerName: string;
    team: "A" | "B";
    shotType: string;
    speedKmh: number | null;
  } | null;
  totalDistanceM: number | null;
  maxPlayerSpeedMps: number | null;
  speedTimeline: Array<Record<string, number | string>>;
  shotDistribution: Array<{ type: string; label: string; count: number; A: number; B: number }>;
  attackDefense: { attackShots: number; defenseShots: number; attackPct: number | null };
  players: PlayerComputedStat[];
  awards: {
    mvp: PlayerComputedStat | null;
    runningMachine: PlayerComputedStat | null;
    bigHitter: PlayerComputedStat | null;
    netKing: PlayerComputedStat | null;
  };
  confidence: {
    rallies: string;
    contacts: string;
    smashSpeed: string;
    court: string;
    movement: string;
    shuttleSpeed: string;
    shotTypes: string;
    winnerError: string;
  };
}

export const PLAYER_DISTINCT_COLORS = ["#2563EB", "#F59E0B", "#EC4899", "#8B5CF6"] as const;

export function buildPlayerColorMap(players: PlayerInfo[]): Record<string, string> {
  const map: Record<string, string> = {};
  const used = new Set<string>();
  players.forEach((p, idx) => {
    const raw = (p.color || "").trim();
    const upper = raw.toUpperCase();
    const isDuplicate = !raw || used.has(upper);
    let picked = isDuplicate ? PLAYER_DISTINCT_COLORS[idx % PLAYER_DISTINCT_COLORS.length] : raw;
    if (used.has(picked.toUpperCase())) {
      picked = PLAYER_DISTINCT_COLORS.find((c) => !used.has(c.toUpperCase())) || PLAYER_DISTINCT_COLORS[idx % 4];
    }
    used.add(picked.toUpperCase());
    map[p.id] = picked;
  });
  return map;
}

const ATTACK_SHOTS = new Set(["Smash", "Drop", "Net"]);
const DEFENSE_SHOTS = new Set(["Clear", "Lift"]);

export const SHOT_TYPE_META: Record<string, { label: string; shortLabel: string; color: string }> = {
  Smash: { label: "Đập cầu (Smash)", shortLabel: "Đập cầu", color: "#DC2626" },
  Drive: { label: "Tạt cầu (Drive)", shortLabel: "Tạt cầu", color: "#2563EB" },
  Clear: { label: "Phông cầu (Clear)", shortLabel: "Phông cầu", color: "#10B981" },
  Drop: { label: "Bỏ nhỏ (Drop)", shortLabel: "Bỏ nhỏ", color: "#8B5CF6" },
  Net: { label: "Gài lưới (Net)", shortLabel: "Gài lưới", color: "#0EA5E9" },
  Lift: { label: "Lẩy cầu (Lift)", shortLabel: "Lẩy cầu", color: "#14B8A6" },
  Serve: { label: "Giao cầu (Serve)", shortLabel: "Giao cầu", color: "#F59E0B" },
  Unknown: { label: "Chưa phân loại", shortLabel: "Chưa phân loại", color: "#64748B" },
};

export function reportedShotType(shot: Shot): NonNullable<Shot["shot_type"]> | "Unknown" {
  return shot.shot_type ?? "Unknown";
}

function inferEndReason(
  rally: Rally,
  rallyShots: Shot[],
  dims: { width: number; length: number }
): { reason: EndReason; source: "manual" | "estimated" } {
  if (rally.end_reason) {
    return { reason: rally.end_reason, source: "manual" };
  }
  const wt = rally.winner_team;
  if (!rallyShots.length || !wt) return { reason: "unknown", source: "estimated" };
  const lastShot = rallyShots[rallyShots.length - 1];
  const lastTeam = lastShot.player_id === "p1" || lastShot.player_id === "p2" ? "A" : "B";
  if (lastTeam === wt) return { reason: "winner", source: "estimated" };
  if (!lastShot.to_court_m) return { reason: "unknown", source: "estimated" };
  const [tx, ty] = lastShot.to_court_m;
  if (tx >= 0 && tx <= dims.width && ty >= 0 && ty <= dims.length) {
    return { reason: "forced_error", source: "estimated" };
  }
  return { reason: "unforced_error", source: "estimated" };
}

function evaluateStyle(
  zones: { front: number; mid: number; back: number } | null,
  distM: number | null,
  maxShotKmh: number | null,
  smashCount: number
): { badge: string; desc: string } {
  if ((maxShotKmh !== null && maxShotKmh >= 120) || smashCount >= 2) {
    return { badge: "Tấn công cuối sân", desc: "Chủ động đập cầu tốc độ cao dứt điểm." };
  }
  if (zones && zones.front >= 38) {
    return { badge: "Kiểm soát lưới", desc: "Bám lưới chủ động, bắt bài và bỏ nhỏ tốt." };
  }
  if (zones && zones.back >= 45) {
    return { badge: "Điều cầu cuối sân", desc: "Bao quát sân sau, phông cầu sâu tạo khoảng trống." };
  }
  if (distM !== null && distM >= 22) {
    return { badge: "Di chuyển rộng", desc: "Phạm vi bao sân lớn, hỗ trợ phòng thủ bền bỉ." };
  }
  return { badge: "Lối chơi cân bằng", desc: "Phân bổ vị trí hài hòa giữa công và thủ." };
}

export function applyEditsToMatch(doc: MatchDocument, edits?: SessionEdits | null): MatchDocument {
  if (!edits) return doc;
  const copy: MatchDocument = structuredClone(doc);
  if (edits.player_names) {
    for (const p of copy.players) {
      const next = edits.player_names[p.id];
      if (next && next.trim()) p.name = next.trim();
    }
  }
  if (edits.rally_overrides) {
    let scoreA = 0;
    let scoreB = 0;
    for (const r of copy.rallies) {
      const ov = edits.rally_overrides[String(r.id)];
      if (ov) {
        if (ov.winner_team === "A" || ov.winner_team === "B") r.winner_team = ov.winner_team;
        if (ov.end_reason) r.end_reason = ov.end_reason;
        if (ov.set_number) r.set_number = ov.set_number;
      }
      if (r.winner_team === "A") {
        scoreA += 1;
        r.score_after = [scoreA, scoreB];
      } else if (r.winner_team === "B") {
        scoreB += 1;
        r.score_after = [scoreA, scoreB];
      }
    }
  }
  return copy;
}

export function computeMatchAnalytics(rawDoc: MatchDocument, edits?: SessionEdits | null): MatchAnalyticsResult {
  const doc = applyEditsToMatch(rawDoc, edits);
  const fps = doc.video?.fps || 30;
  const startFrame = doc.video?.start_frame || 0;
  const dims = doc.court?.dims_m || { width: 6.1, length: 13.4, net_y: 6.7 };
  const colorMap = buildPlayerColorMap(doc.players);
  const playerMap = Object.fromEntries(doc.players.map((p) => [p.id, { ...p, color: colorMap[p.id] }]));
  const shotsByRally = new Map<number, Shot[]>();
  doc.shots.forEach((s) => {
    const arr = shotsByRally.get(s.rally_id) || [];
    arr.push(s);
    shotsByRally.set(s.rally_id, arr);
  });

  const rallies: ComputedRallyRow[] = [];
  const scoreTimeline: MatchAnalyticsResult["scoreTimeline"] = [
    { label: "0", teamA: 0, teamB: 0, frame: 0, winner: "-" },
  ];
  const outcomes: MatchAnalyticsResult["outcomes"] = {
    A: { winner: 0, unforced_error: 0, forced_error: 0, unknown: 0 },
    B: { winner: 0, unforced_error: 0, forced_error: 0, unknown: 0 },
  };
  let scoreA = 0;
  let scoreB = 0;
  let curStreakA = 0;
  let curStreakB = 0;
  let maxStreakA = 0;
  let maxStreakB = 0;
  let hasManualEdit = false;

  for (const r of doc.rallies) {
    const rShots = shotsByRally.get(r.id) || [];
    const wt = r.winner_team ?? null;
    if (wt === "A") {
      scoreA += 1;
      curStreakA += 1;
      curStreakB = 0;
      maxStreakA = Math.max(maxStreakA, curStreakA);
    } else if (wt === "B") {
      scoreB += 1;
      curStreakB += 1;
      curStreakA = 0;
      maxStreakB = Math.max(maxStreakB, curStreakB);
    } else {
      curStreakA = 0;
      curStreakB = 0;
    }

    const { reason, source } = inferEndReason(r, rShots, dims);
    if (source === "manual") hasManualEdit = true;
    if (wt) {
      if (reason === "winner") outcomes[wt].winner += 1;
      else if (reason === "unforced_error" || reason === "forced_error") {
        const loser = wt === "A" ? "B" : "A";
        outcomes[loser][reason] += 1;
      } else {
        outcomes[wt].unknown += 1;
      }
    }

    const sa = r.score_after ? r.score_after[0] : scoreA;
    const sb = r.score_after ? r.score_after[1] : scoreB;
    const row: ComputedRallyRow = {
      id: r.id,
      setNumber: r.set_number || 1,
      startFrame: r.start_frame,
      endFrame: r.end_frame,
      durationSec: Number(Math.max(0, (r.end_frame - r.start_frame) / fps).toFixed(2)),
      shotCount: r.shot_count ?? rShots.length,
      winnerTeam: wt,
      scoreA: sa,
      scoreB: sb,
      endReason: reason,
      endReasonSource: source,
    };
    rallies.push(row);
    scoreTimeline.push({
      label: `Pha ${r.id}`,
      teamA: sa,
      teamB: sb,
      frame: r.end_frame,
      winner: wt ? `Đội ${wt}` : "-",
    });
  }

  const finalScoreA = edits?.score_override ? edits.score_override.teamA : scoreA;
  const finalScoreB = edits?.score_override ? edits.score_override.teamB : scoreB;
  const longestRally = rallies.length
    ? [...rallies].sort((a, b) => b.shotCount - a.shotCount || b.durationSec - a.durationSec)[0]
    : null;
  const avgShotsPerRally = rallies.length
    ? Number((rallies.reduce((acc, r) => acc + r.shotCount, 0) / rallies.length).toFixed(1))
    : 0;

  const bucketDefs = [
    { label: "1–3 cú", min: 0, max: 3 },
    { label: "4–6 cú", min: 4, max: 6 },
    { label: "7–10 cú", min: 7, max: 10 },
    { label: "11+ cú", min: 11, max: 9999 },
  ];
  const rallyLengthBuckets = bucketDefs.map((b) => ({
    bucket: b.label,
    count: rallies.filter((r) => r.shotCount >= b.min && r.shotCount <= b.max).length,
  }));

  const smashByTeam = { A: 0, B: 0 };
  const smashSpeeds: number[] = [];
  const smashSpeedSeries: MatchAnalyticsResult["smashSpeedSeries"] = [];
  const measuredSpeeds: number[] = [];
  const distByType: Record<string, { total: number; A: number; B: number }> = {};

  let bestShotRaw: Shot | null = null;
  let totalAttack = 0;
  let totalDefense = 0;

  doc.shots.forEach((s) => {
    const st = reportedShotType(s);
    const p = playerMap[s.player_id];
    const team: "A" | "B" = p?.team || (s.player_id === "p1" || s.player_id === "p2" ? "A" : "B");
    if (!distByType[st]) distByType[st] = { total: 0, A: 0, B: 0 };
    distByType[st].total += 1;
    distByType[st][team] += 1;

    if (ATTACK_SHOTS.has(st)) totalAttack += 1;
    else if (DEFENSE_SHOTS.has(st)) totalDefense += 1;

    if (s.speed_kmh !== null && s.speed_kmh !== undefined) {
      measuredSpeeds.push(s.speed_kmh);
      if (!bestShotRaw || (bestShotRaw.speed_kmh ?? -1) < s.speed_kmh) {
        bestShotRaw = s;
      }
    }
    if (st === "Smash") {
      smashByTeam[team] += 1;
      if (s.speed_kmh !== null && s.speed_kmh !== undefined) {
        smashSpeeds.push(s.speed_kmh);
        smashSpeedSeries.push({
          idx: s.idx,
          timeSec: Number(((startFrame + s.frame) / fps).toFixed(1)),
          speedKmh: s.speed_kmh,
          player: p?.name || s.player_id,
          team,
        });
      }
    }
  });
  if (!bestShotRaw && doc.shots.length > 0) bestShotRaw = doc.shots[0];

  const isCalibrated = doc.court?.calibrated !== false && Boolean(doc.court?.homography_img_to_court);
  const players: PlayerComputedStat[] = doc.players.map((p: PlayerInfo) => {
    const ps = doc.summary?.[p.id] || {
      total_distance_m: isCalibrated ? 0 : null,
      avg_speed_mps: isCalibrated ? 0 : null,
      max_speed_mps: isCalibrated ? 0 : null,
      zones_pct: isCalibrated ? { front: 0, mid: 0, back: 0 } : null,
      kcal_total: null,
    };
    const pShots = doc.shots.filter((s) => s.player_id === p.id);
    const pTypes: Record<string, number> = {};
    let pAtt = 0;
    let pDef = 0;
    const pSmashSpd: number[] = [];
    const pAllSpd: number[] = [];

    pShots.forEach((s) => {
      const st = reportedShotType(s);
      pTypes[st] = (pTypes[st] || 0) + 1;
      if (ATTACK_SHOTS.has(st)) pAtt += 1;
      else if (DEFENSE_SHOTS.has(st)) pDef += 1;
      if (s.speed_kmh !== null && s.speed_kmh !== undefined) {
        pAllSpd.push(s.speed_kmh);
        if (st === "Smash") pSmashSpd.push(s.speed_kmh);
      }
    });

    const maxShotKmh = pAllSpd.length ? Math.max(...pAllSpd) : null;
    const maxSmashKmh = pSmashSpd.length ? Math.max(...pSmashSpd) : null;
    const distVal = ps.total_distance_m !== null && ps.total_distance_m !== undefined ? Number(ps.total_distance_m.toFixed(2)) : null;
    const avgMpsVal = ps.avg_speed_mps !== null && ps.avg_speed_mps !== undefined ? Number(ps.avg_speed_mps.toFixed(2)) : null;
    const maxMpsVal = ps.max_speed_mps !== null && ps.max_speed_mps !== undefined ? Number(ps.max_speed_mps.toFixed(2)) : null;
    const zonesVal = ps.zones_pct ?? (isCalibrated ? { front: 0, mid: 0, back: 0 } : null);
    const style = evaluateStyle(zonesVal, distVal, maxShotKmh, pTypes.Smash || 0);
    const adDenom = pAtt + pDef;

    return {
      id: p.id,
      name: p.name,
      team: p.team,
      color: colorMap[p.id] || p.color,
      totalDistanceM: distVal,
      avgSpeedMps: avgMpsVal,
      maxSpeedMps: maxMpsVal,
      avgSpeedKmh: avgMpsVal !== null ? Number((avgMpsVal * 3.6).toFixed(1)) : null,
      maxSpeedKmh: maxMpsVal !== null ? Number((maxMpsVal * 3.6).toFixed(1)) : null,
      kcalTotal: ps.kcal_total ?? null,
      zonesPct: zonesVal,
      shotCount: pShots.length,
      smashCount: pTypes.Smash || 0,
      maxSmashKmh: maxSmashKmh !== null ? Number(maxSmashKmh.toFixed(1)) : null,
      maxShotKmh: maxShotKmh !== null ? Number(maxShotKmh.toFixed(1)) : null,
      shotTypes: pTypes,
      attackShots: pAtt,
      defenseShots: pDef,
      attackPct: adDenom > 0 ? Number(((100 * pAtt) / adDenom).toFixed(1)) : null,
      styleBadge: style.badge,
      styleDesc: style.desc,
    };
  });

  // Sample running speed timeline every ~0.5s
  const stepFrames = Math.max(1, Math.round(fps * 0.5));
  const speedTimeline: Array<Record<string, number | string>> = [];
  for (let i = 0; i < doc.frames.length; i += stepFrames) {
    const fr = doc.frames[i];
    const entry: Record<string, number | string> = {
      timeLabel: `${fr.t.toFixed(1)}s`,
      t: Number(fr.t.toFixed(1)),
    };
    for (const p of doc.players) {
      const pf = fr.players?.[p.id];
      entry[p.id] = isCalibrated && pf?.speed_mps !== null && pf?.speed_mps !== undefined
        ? Number((pf.speed_mps * 3.6).toFixed(1))
        : (pf?.energy ?? 0);
    }
    speedTimeline.push(entry);
  }

  // Awards
  const byDist = [...players].sort((a, b) => (b.totalDistanceM ?? -1) - (a.totalDistanceM ?? -1));
  const byShots = [...players].sort((a, b) => b.shotCount - a.shotCount);
  const mvp = players.length
    ? [...players].sort((a, b) => {
        const ra = (isCalibrated ? byDist.findIndex((x) => x.id === a.id) : 0) + byShots.findIndex((x) => x.id === a.id);
        const rb = (isCalibrated ? byDist.findIndex((x) => x.id === b.id) : 0) + byShots.findIndex((x) => x.id === b.id);
        return ra - rb || (b.totalDistanceM ?? 0) - (a.totalDistanceM ?? 0);
      })[0]
    : null;
  const runningMachine = isCalibrated ? (byDist[0] || null) : null;
  const bigHitter = byShots[0] || null;
  const netKing = isCalibrated ? ([...players].sort((a, b) => (b.zonesPct?.front ?? 0) - (a.zonesPct?.front ?? 0))[0] || null) : null;

  const possiblePositions = doc.frames.length * doc.players.length;
  let trackedPositions = 0;
  for (const frame of doc.frames) {
    for (const player of doc.players) {
      const sample = frame.players[player.id];
      if (isCalibrated ? (sample?.bbox_px && sample.foot_court_m) : (sample?.bbox_px && sample?.foot_px)) trackedPositions++;
    }
  }
  const visibleContacts = doc.shots.filter((shot) => {
    const frame = doc.frames[shot.frame];
    return frame?.court_visible !== false && frame?.shuttle?.visible && !frame.shuttle.interpolated
      && frame.players[shot.player_id]?.bbox_px;
  }).length;
  const smashCount = smashByTeam.A + smashByTeam.B;
  const adTotal = totalAttack + totalDefense;
  const validDists = players.map((p) => p.totalDistanceM).filter((v): v is number => v !== null);
  const validSpeeds = players.map((p) => p.maxSpeedMps).filter((v): v is number => v !== null);

  return {
    isCalibrated,
    score: { teamA: finalScoreA, teamB: finalScoreB },
    streaks: { maxStreakA, maxStreakB },
    ralliesCount: rallies.length,
    shotsCount: doc.shots.length,
    avgShotsPerRally,
    longestRally,
    rallyLengthBuckets,
    rallies,
    scoreTimeline,
    outcomes,
    smashCount: smashByTeam.A + smashByTeam.B,
    smashByTeam,
    maxSmashKmh: smashSpeeds.length ? Number(Math.max(...smashSpeeds).toFixed(1)) : null,
    avgSmashKmh: smashSpeeds.length
      ? Number((smashSpeeds.reduce((a, b) => a + b, 0) / smashSpeeds.length).toFixed(1))
      : null,
    smashSpeedSeries,
    bestShot: bestShotRaw
      ? {
          idx: bestShotRaw.idx,
          frame: bestShotRaw.frame,
          timeSec: Number(((startFrame + bestShotRaw.frame) / fps).toFixed(2)),
          playerId: bestShotRaw.player_id,
          playerName: playerMap[bestShotRaw.player_id]?.name || bestShotRaw.player_id,
          team: playerMap[bestShotRaw.player_id]?.team || "A",
          shotType: reportedShotType(bestShotRaw),
          speedKmh: bestShotRaw.speed_kmh,
        }
      : null,
    totalDistanceM: validDists.length ? Number(validDists.reduce((acc, v) => acc + v, 0).toFixed(2)) : null,
    maxPlayerSpeedMps: validSpeeds.length ? Number(Math.max(...validSpeeds).toFixed(2)) : null,
    speedTimeline,
    shotDistribution: Object.entries(distByType)
      .map(([type, counts]) => ({
        type,
        label: SHOT_TYPE_META[type]?.label || type,
        count: counts.total,
        A: counts.A,
        B: counts.B,
      }))
      .sort((a, b) => b.count - a.count),
    attackDefense: {
      attackShots: totalAttack,
      defenseShots: totalDefense,
      attackPct: adTotal > 0 ? Number(((100 * totalAttack) / adTotal).toFixed(1)) : null,
    },
    players,
    awards: { mvp, runningMachine, bigHitter, netKing },
    confidence: {
      court:
        isCalibrated && doc.court?.reproj_error_m !== null && doc.court?.reproj_error_m !== undefined && Number.isFinite(doc.court.reproj_error_m)
          ? `Sai số chiếu ${doc.court.reproj_error_m.toFixed(3)} m`
          : "Không căn sân (Tự động theo dõi người & cầu)",
      rallies: "Pha do AI tách",
      contacts: `${visibleContacts}/${doc.shots.length} cú thấy cả cầu và người`,
      movement: possiblePositions ? `Có vị trí ở ${Math.round(100 * trackedPositions / possiblePositions)}% mẫu VĐV` : "Chưa đo được",
      shuttleSpeed: `${measuredSpeeds.length}/${doc.shots.length} cú có tốc độ ước tính`,
      smashSpeed: smashCount ? `${smashSpeeds.length}/${smashCount} Smash có tốc độ ước tính` : "Chưa ghi nhận Smash",
      shotTypes: doc.shots.length ? "AI phân loại · chưa đối chiếu" : "Chưa ghi nhận cú đánh",
      winnerError: hasManualEdit ? "Thủ công" : "Thấp (Ước lượng)",
    },
  };
}

export function formatDurationVi(seconds: number): string {
  const s = Math.max(1, Math.round(seconds || 0));
  if (s < 60) return `${s} giây`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return rem > 0 ? `${m} phút ${rem} giây` : `${m} phút`;
}
