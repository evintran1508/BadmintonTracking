import type { MatchDocument, PlayerInfo, Rally, Shot } from "../types/match";

export type ConfidenceTier = "Cao" | "Khá" | "Trung bình" | "Thấp" | "Thủ công" | "Chưa đo được" | "Thấp (Ước lượng)";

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
  totalDistanceM: number;
  avgSpeedMps: number;
  maxSpeedMps: number;
  avgSpeedKmh: number;
  maxSpeedKmh: number;
  kcalTotal: number | null;
  zonesPct: { front: number; mid: number; back: number };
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
  totalDistanceM: number;
  maxPlayerSpeedMps: number;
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
    court: ConfidenceTier;
    movement: ConfidenceTier;
    shuttleSpeed: ConfidenceTier;
    shotTypes: ConfidenceTier;
    winnerError: ConfidenceTier;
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
  Smash: { label: "Đập cầu (Smash)", shortLabel: "SMASH", color: "#F97316" },
  Drive: { label: "Phản tạt (Drive)", shortLabel: "DRIVE", color: "#2563EB" },
  Clear: { label: "Phông cầu (Clear)", shortLabel: "CLEAR", color: "#10B981" },
  Drop: { label: "Bỏ nhỏ (Drop)", shortLabel: "DROP SHOT", color: "#8B5CF6" },
  Net: { label: "Bắt lưới (Net Shot)", shortLabel: "NET SHOT", color: "#06B6D4" },
  Lift: { label: "Phòng thủ (Lift)", shortLabel: "LIFT", color: "#14B8A6" },
  Serve: { label: "Giao cầu (Serve)", shortLabel: "SERVE", color: "#EAB308" },
};

export function inferShotType(shot: Shot, index: number): string {
  if (shot.shot_type) return shot.shot_type;
  if (index === 0 && (shot.speed_kmh === null || shot.speed_kmh < 105)) return "Serve";
  const spd = shot.speed_kmh;
  if (spd !== null && spd >= 78) return "Smash";
  const distNet = shot.to_court_m ? Math.abs(shot.to_court_m[1] - 6.7) : 3.0;
  if (distNet <= 2.4 && (spd === null || spd < 75)) return "Drop";
  if (distNet >= 3.8) return "Clear";
  return "Drive";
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
  const [tx, ty] = lastShot.to_court_m;
  if (tx >= 0 && tx <= dims.width && ty >= 0 && ty <= dims.length) {
    return { reason: "forced_error", source: "estimated" };
  }
  return { reason: "unforced_error", source: "estimated" };
}

function evaluateStyle(
  zones: { front: number; mid: number; back: number },
  distM: number,
  maxShotKmh: number | null,
  smashCount: number
): { badge: string; desc: string } {
  if ((maxShotKmh !== null && maxShotKmh >= 120) || smashCount >= 2) {
    return { badge: "Tấn công cuối sân", desc: "Chủ động đập cầu tốc độ cao dứt điểm." };
  }
  if (zones.front >= 38) {
    return { badge: "Kiểm soát lưới", desc: "Bám lưới chủ động, bắt bài và bỏ nhỏ tốt." };
  }
  if (zones.back >= 45) {
    return { badge: "Điều cầu cuối sân", desc: "Bao quát sân sau, phông cầu sâu tạo khoảng trống." };
  }
  if (distM >= 22) {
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

  doc.shots.forEach((s, idx) => {
    const st = inferShotType(s, idx);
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

  const players: PlayerComputedStat[] = doc.players.map((p: PlayerInfo) => {
    const ps = doc.summary?.[p.id] || {
      total_distance_m: 0,
      avg_speed_mps: 0,
      max_speed_mps: 0,
      zones_pct: { front: 0, mid: 0, back: 0 },
      kcal_total: null,
    };
    const pShots = doc.shots.filter((s) => s.player_id === p.id);
    const pTypes: Record<string, number> = {};
    let pAtt = 0;
    let pDef = 0;
    const pSmashSpd: number[] = [];
    const pAllSpd: number[] = [];

    pShots.forEach((s, i) => {
      const st = inferShotType(s, i);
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
    const style = evaluateStyle(ps.zones_pct, ps.total_distance_m, maxShotKmh, pTypes.Smash || 0);
    const adDenom = pAtt + pDef;

    return {
      id: p.id,
      name: p.name,
      team: p.team,
      color: colorMap[p.id] || p.color,
      totalDistanceM: Number((ps.total_distance_m || 0).toFixed(2)),
      avgSpeedMps: Number((ps.avg_speed_mps || 0).toFixed(2)),
      maxSpeedMps: Number((ps.max_speed_mps || 0).toFixed(2)),
      avgSpeedKmh: Number(((ps.avg_speed_mps || 0) * 3.6).toFixed(1)),
      maxSpeedKmh: Number(((ps.max_speed_mps || 0) * 3.6).toFixed(1)),
      kcalTotal: ps.kcal_total ?? null,
      zonesPct: ps.zones_pct || { front: 0, mid: 0, back: 0 },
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
      entry[p.id] = pf ? Number((pf.speed_mps * 3.6).toFixed(1)) : 0;
    }
    speedTimeline.push(entry);
  }

  // Awards
  const byDist = [...players].sort((a, b) => b.totalDistanceM - a.totalDistanceM);
  const byShots = [...players].sort((a, b) => b.shotCount - a.shotCount);
  const mvp = players.length
    ? [...players].sort((a, b) => {
        const ra = byDist.findIndex((x) => x.id === a.id) + byShots.findIndex((x) => x.id === a.id);
        const rb = byDist.findIndex((x) => x.id === b.id) + byShots.findIndex((x) => x.id === b.id);
        return ra - rb || b.totalDistanceM - a.totalDistanceM;
      })[0]
    : null;
  const runningMachine = byDist[0] || null;
  const bigHitter = byShots[0] || null;
  const netKing = [...players].sort((a, b) => b.zonesPct.front - a.zonesPct.front)[0] || null;

  const reprojErr = doc.court?.reproj_error_m ?? 999;
  const avgSpeedConf = doc.shots.length
    ? doc.shots.reduce((acc, s) => acc + (s.speed_confidence || 0), 0) / doc.shots.length
    : 0;
  const adTotal = totalAttack + totalDefense;

  return {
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
          shotType: inferShotType(bestShotRaw, bestShotRaw.idx - 1),
          speedKmh: bestShotRaw.speed_kmh,
        }
      : null,
    totalDistanceM: Number(players.reduce((acc, p) => acc + p.totalDistanceM, 0).toFixed(2)),
    maxPlayerSpeedMps: Number(Math.max(0, ...players.map((p) => p.maxSpeedMps)).toFixed(2)),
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
      court: reprojErr <= 0.25 ? "Cao" : "Thấp",
      movement: reprojErr <= 0.25 ? "Khá" : "Trung bình",
      shuttleSpeed: measuredSpeeds.length
        ? avgSpeedConf >= 0.6
          ? "Trung bình"
          : "Thấp"
        : "Chưa đo được",
      shotTypes: doc.shots.length ? "Thấp–TB" as ConfidenceTier : "Chưa đo được",
      winnerError: hasManualEdit ? "Thủ công" : "Thấp (Ước lượng)",
    },
  };
}
