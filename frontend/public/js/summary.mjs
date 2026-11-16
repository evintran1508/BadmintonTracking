/**
 * BWF Game Summary & MVP Award Engine (V-SKOR Style)
 */
export function computeGameAwards(matchData) {
  if (!matchData?.players?.length) return null;

  const playerShots = {};
  for (const p of matchData.players) {
    playerShots[p.id] = 0;
  }
  for (const s of matchData.shots || []) {
    if (playerShots[s.player_id] !== undefined) {
      playerShots[s.player_id] += 1;
    }
  }

  const list = matchData.players.map((p) => {
    const s = matchData.summary?.[p.id] || {
      total_distance_m: 0,
      avg_speed_mps: 0,
      max_speed_mps: 0,
      zones_pct: { front: 0, mid: 0, back: 0 },
    };
    const shotsCount = playerShots[p.id] || 0;
    const dist = s.total_distance_m || 0;
    const netPct = s.zones_pct?.front || 0;
    return {
      player: p,
      dist,
      shotsCount,
      netPct,
      summary: s,
    };
  });

  // Calculate MVP based on combined rank (distance + shot count)
  const byDist = [...list].sort((a, b) => b.dist - a.dist);
  const byShots = [...list].sort((a, b) => b.shotsCount - a.shotsCount);

  list.forEach((item) => {
    const distRank = byDist.findIndex((x) => x.player.id === item.player.id);
    const shotRank = byShots.findIndex((x) => x.player.id === item.player.id);
    item.combinedScore = distRank + shotRank; // lower is better
  });

  const sortedMvp = [...list].sort((a, b) => a.combinedScore - b.combinedScore || b.dist - a.dist);
  const mvp = sortedMvp[0];

  const pool = list.filter((x) => x.player.id !== mvp.player.id);

  // 1. Running Machine: most distance
  const runningMachine = pool.length ? [...pool].sort((a, b) => b.dist - a.dist)[0] : mvp;
  const pool2 = pool.filter((x) => x.player.id !== runningMachine.player.id);

  // 2. Big Hitter: most shots
  const bigHitter = pool2.length ? [...pool2].sort((a, b) => b.shotsCount - a.shotsCount)[0] : (pool[0] || mvp);
  const pool3 = pool2.filter((x) => x.player.id !== bigHitter.player.id);

  // 3. Net King: highest net percentage
  const netKing = pool3.length ? [...pool3].sort((a, b) => b.netPct - a.netPct)[0] : (pool2[0] || pool[0] || mvp);

  return {
    totalShots: matchData.shots?.length || 0,
    totalRallies: matchData.rallies?.length || 1,
    durationSec: Math.round(matchData.video?.duration_sec || 0),
    mvp,
    runningMachine,
    bigHitter,
    netKing,
    all: list,
  };
}

/**
 * Capture player portrait avatar from video element at player's best frame bbox.
 */
export function capturePlayerAvatar(videoEl, matchData, playerId) {
  if (!videoEl || !matchData?.frames?.length) return null;
  // Find a frame where the player is clearly detected
  let bestBbox = null;
  for (let f = 0; f < matchData.frames.length; f += 5) {
    const pf = matchData.frames[f]?.players?.[playerId];
    if (pf?.bbox_px) {
      bestBbox = pf.bbox_px;
      break;
    }
  }
  if (!bestBbox) return null;

  try {
    const [bx1, by1, bx2, by2] = bestBbox;
    const bw = Math.max(20, bx2 - bx1);
    const bh = Math.max(30, by2 - by1);

    const canvas = document.createElement("canvas");
    canvas.width = 120;
    canvas.height = 140;
    const ctx = canvas.getContext("2d");

    // Draw upper 60% of bbox (head and torso)
    const torsoH = bh * 0.65;
    ctx.drawImage(
      videoEl,
      Math.max(0, bx1),
      Math.max(0, by1),
      Math.min(videoEl.videoWidth - bx1, bw),
      Math.min(videoEl.videoHeight - by1, torsoH),
      0,
      0,
      120,
      140
    );
    return canvas.toDataURL("image/jpeg", 0.85);
  } catch {
    return null;
  }
}

