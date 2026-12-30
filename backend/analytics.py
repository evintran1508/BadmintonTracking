from __future__ import annotations
import copy
from typing import Any, Dict, List, Optional, Tuple


ATTACK_SHOTS = {"Smash", "Drop", "Net"}
DEFENSE_SHOTS = {"Clear", "Lift"}


def apply_session_edits(match_doc: Dict[str, Any], edits: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a copy of `match_doc` merged with non-destructive user edits."""
    doc = copy.deepcopy(match_doc)
    if not edits:
        return doc

    player_names = edits.get("player_names") or {}
    if isinstance(player_names, dict):
        for p in doc.get("players", []):
            pid = p.get("id")
            if pid in player_names and str(player_names[pid]).strip():
                p["name"] = str(player_names[pid]).strip()

    rally_overrides = edits.get("rally_overrides") or {}
    if isinstance(rally_overrides, dict):
        score_a = 0
        score_b = 0
        for r in doc.get("rallies", []):
            rid = str(r.get("id"))
            ov = rally_overrides.get(rid)
            if isinstance(ov, dict):
                if ov.get("winner_team") in ("A", "B"):
                    r["winner_team"] = ov["winner_team"]
                if ov.get("end_reason") in ("winner", "unforced_error", "forced_error", "unknown"):
                    r["end_reason"] = ov["end_reason"]
                if isinstance(ov.get("set_number"), int) and ov["set_number"] >= 1:
                    r["set_number"] = ov["set_number"]
            wt = r.get("winner_team")
            if wt == "A":
                score_a += 1
                r["score_after"] = [score_a, score_b]
            elif wt == "B":
                score_b += 1
                r["score_after"] = [score_a, score_b]

    return doc


def _infer_rally_end_reason(
    rally: Dict[str, Any],
    rally_shots: List[Dict[str, Any]],
    court_dims: Dict[str, Any],
) -> Tuple[str, str]:
    """Return (end_reason, source) where source is 'manual' or 'estimated'."""
    explicit = rally.get("end_reason")
    if explicit in ("winner", "unforced_error", "forced_error", "unknown"):
        return explicit, "manual"

    winner = rally.get("winner_team")
    if not rally_shots or winner not in ("A", "B"):
        return "unknown", "estimated"

    last_shot = rally_shots[-1]
    pid = last_shot.get("player_id", "")
    last_team = "A" if pid in ("p1", "p2") else "B"
    if last_team == winner:
        return "winner", "estimated"

    # Last hitter lost the rally -> estimated unforced error (requires user verification)
    w_m = float(court_dims.get("width") or 6.1)
    l_m = float(court_dims.get("length") or 13.4)
    to_m = last_shot.get("to_court_m")
    if isinstance(to_m, (list, tuple)) and len(to_m) == 2:
        tx, ty = float(to_m[0]), float(to_m[1])
        if 0.0 <= tx <= w_m and 0.0 <= ty <= l_m:
            return "forced_error", "estimated"
    return "unforced_error", "estimated"


def _compute_streaks(winners: List[Optional[str]]) -> Dict[str, int]:
    max_a = 0
    max_b = 0
    cur_a = 0
    cur_b = 0
    for w in winners:
        if w == "A":
            cur_a += 1
            cur_b = 0
            max_a = max(max_a, cur_a)
        elif w == "B":
            cur_b += 1
            cur_a = 0
            max_b = max(max_b, cur_b)
        else:
            cur_a = 0
            cur_b = 0
    return {"max_streak_a": max_a, "max_streak_b": max_b}


def compute_session_analytics(
    match_doc: Dict[str, Any],
    edits: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Nhóm A & Nhóm B metrics strictly from MatchDocument (Rule 9: null if unmeasurable)."""
    doc = apply_session_edits(match_doc, edits)
    fps = float(doc.get("video", {}).get("fps") or 30.0)
    duration_sec = float(doc.get("video", {}).get("duration_sec") or 0.0)
    court = doc.get("court") or {}
    calibrated = court.get("calibrated") is not False and bool(court.get("homography_img_to_court"))
    dims_m = court.get("dims_m") or {"width": 6.1, "length": 13.4, "net_y": 6.7}
    reproj_err = court.get("reproj_error_m")
    players = doc.get("players") or []
    player_map = {p["id"]: p for p in players if "id" in p}
    shots = doc.get("shots") or []
    rallies = doc.get("rallies") or []
    summary = doc.get("summary") or {}

    shots_by_rally: Dict[int, List[Dict[str, Any]]] = {}
    for s in shots:
        shots_by_rally.setdefault(int(s.get("rally_id", 1)), []).append(s)

    # Nhóm A: Rallies, score timeline, streaks, winner/error
    rally_rows: List[Dict[str, Any]] = []
    winners_seq: List[Optional[str]] = []
    outcome_counts = {
        "A": {"winner": 0, "unforced_error": 0, "forced_error": 0, "unknown": 0},
        "B": {"winner": 0, "unforced_error": 0, "forced_error": 0, "unknown": 0},
    }
    score_a = 0
    score_b = 0
    has_manual_rally_edit = False

    for r in rallies:
        rid = int(r.get("id", len(rally_rows) + 1))
        r_shots = shots_by_rally.get(rid, [])
        wt = r.get("winner_team")
        if wt == "A":
            score_a += 1
        elif wt == "B":
            score_b += 1
        end_reason, src = _infer_rally_end_reason(r, r_shots, dims_m)
        if src == "manual":
            has_manual_rally_edit = True
        winners_seq.append(wt)
        if wt in ("A", "B"):
            # Winner gets winner credit; loser gets error attribution if end_reason is error
            if end_reason == "winner":
                outcome_counts[wt]["winner"] += 1
            elif end_reason in ("unforced_error", "forced_error"):
                loser = "B" if wt == "A" else "A"
                outcome_counts[loser][end_reason] += 1
            else:
                outcome_counts[wt]["unknown"] += 1

        sf = int(r.get("start_frame", 0))
        ef = int(r.get("end_frame", sf))
        rally_rows.append(
            {
                "id": rid,
                "set_number": r.get("set_number") or 1,
                "start_frame": sf,
                "end_frame": ef,
                "duration_sec": round(max(0.0, (ef - sf) / max(1.0, fps)), 2),
                "shot_count": int(r.get("shot_count", len(r_shots))),
                "winner_team": wt,
                "score_after": r.get("score_after") or [score_a, score_b],
                "end_reason": end_reason,
                "end_reason_source": src,
            }
        )

    score_ov = (edits or {}).get("score_override")
    final_score_a = int(score_ov["teamA"]) if isinstance(score_ov, dict) and "teamA" in score_ov else score_a
    final_score_b = int(score_ov["teamB"]) if isinstance(score_ov, dict) and "teamB" in score_ov else score_b
    streaks = _compute_streaks(winners_seq)

    longest_rally = max(rally_rows, key=lambda x: (x["shot_count"], x["duration_sec"]), default=None)
    avg_shots_per_rally = round(sum(r["shot_count"] for r in rally_rows) / len(rally_rows), 2) if rally_rows else 0.0

    # Smash & shot speed metrics (Rule 9: null if unmeasurable)
    smash_shots = [s for s in shots if s.get("shot_type") == "Smash"]
    smash_speeds = [float(s["speed_kmh"]) for s in smash_shots if s.get("speed_kmh") is not None]
    measured_speeds = [float(s["speed_kmh"]) for s in shots if s.get("speed_kmh") is not None]
    best_shot = max(
        (s for s in shots if s.get("speed_kmh") is not None),
        key=lambda s: float(s["speed_kmh"]),
        default=(shots[0] if shots else None),
    )

    # Nhóm B: Player movement, shot types, attack/defense
    shot_dist_global: Dict[str, int] = {}
    player_stats: List[Dict[str, Any]] = []
    total_distance_all: Optional[float] = 0.0 if calibrated else None
    has_any_dist = False
    total_attack = 0
    total_defense = 0

    for p in players:
        pid = p["id"]
        ps = summary.get(pid) or {}
        p_shots = [s for s in shots if s.get("player_id") == pid]
        p_types: Dict[str, int] = {}
        p_attack = 0
        p_defense = 0
        p_smash_speeds: List[float] = []
        p_speeds: List[float] = []

        for s in p_shots:
            st = s.get("shot_type") or "Drive"
            p_types[st] = p_types.get(st, 0) + 1
            shot_dist_global[st] = shot_dist_global.get(st, 0) + 1
            if st in ATTACK_SHOTS:
                p_attack += 1
                total_attack += 1
            elif st in DEFENSE_SHOTS:
                p_defense += 1
                total_defense += 1
            if s.get("speed_kmh") is not None:
                val = float(s["speed_kmh"])
                p_speeds.append(val)
                if st == "Smash":
                    p_smash_speeds.append(val)

        raw_dist = ps.get("total_distance_m")
        dist_m = round(float(raw_dist), 2) if raw_dist is not None else None
        if dist_m is not None:
            has_any_dist = True
            total_distance_all = round((total_distance_all or 0.0) + dist_m, 2)
        raw_avg_spd = ps.get("avg_speed_mps")
        raw_max_spd = ps.get("max_speed_mps")
        avg_spd_mps = float(raw_avg_spd) if raw_avg_spd is not None else None
        max_spd_mps = float(raw_max_spd) if raw_max_spd is not None else None
        ad_denom = p_attack + p_defense

        player_stats.append(
            {
                "id": pid,
                "name": p.get("name", pid),
                "team": p.get("team", "A"),
                "color": p.get("color", "#2563EB"),
                "total_distance_m": dist_m,
                "avg_speed_mps": round(avg_spd_mps, 2) if avg_spd_mps is not None else None,
                "max_speed_mps": round(max_spd_mps, 2) if max_spd_mps is not None else None,
                "avg_speed_kmh": round(avg_spd_mps * 3.6, 1) if avg_spd_mps is not None else None,
                "max_speed_kmh": round(max_spd_mps * 3.6, 1) if max_spd_mps is not None else None,
                "kcal_total": ps.get("kcal_total"),
                "zones_pct": ps.get("zones_pct") if ps.get("zones_pct") is not None else ({"front": 0.0, "mid": 0.0, "back": 0.0} if calibrated else None),
                "shot_count": len(p_shots),
                "smash_count": p_types.get("Smash", 0),
                "max_smash_kmh": round(max(p_smash_speeds), 1) if p_smash_speeds else None,
                "max_shot_kmh": round(max(p_speeds), 1) if p_speeds else None,
                "shot_types": p_types,
                "attack_shots": p_attack,
                "defense_shots": p_defense,
                "attack_pct": round(100.0 * p_attack / ad_denom, 1) if ad_denom > 0 else None,
            }
        )
    if not has_any_dist and not calibrated:
        total_distance_all = None

    ad_total = total_attack + total_defense
    avg_conf = (
        round(sum(float(s.get("speed_confidence", 0.0)) for s in shots) / len(shots), 2)
        if shots
        else 0.0
    )

    max_p_speeds = [p["max_speed_mps"] for p in player_stats if p["max_speed_mps"] is not None]
    confidence = {
        "court": (
            "Cao" if (calibrated and reproj_err is not None and float(reproj_err) <= 0.25)
            else ("Thấp" if calibrated else "Không căn sân (Tự động theo dõi người & cầu)")
        ),
        "movement": (
            "Khá" if (calibrated and reproj_err is not None and float(reproj_err) <= 0.25)
            else ("Trung bình" if calibrated else ("Tự động đo theo vạch sân" if has_any_dist else "Tọa độ khung hình"))
        ),
        "shuttle_speed": (
            "Trung bình"
            if (measured_speeds and avg_conf >= 0.6)
            else ("Thấp" if measured_speeds else "Chưa đo được")
        ),
        "shot_types": "Thấp–TB" if shots else "Chưa đo được",
        "winner_error": "Thủ công" if has_manual_rally_edit else "Thấp (Ước lượng)",
    }

    return {
        "match_id": doc.get("match_id"),
        "mode": court.get("mode", "doubles"),
        "calibrated": calibrated,
        "duration_sec": round(duration_sec, 2),
        "total_frames": int(doc.get("video", {}).get("total_frames") or 0),
        "fps": round(fps, 2),
        "reproj_error_m": reproj_err,
        "score": {"teamA": final_score_a, "teamB": final_score_b},
        "streaks": streaks,
        "rallies_count": len(rally_rows),
        "shots_count": len(shots),
        "avg_shots_per_rally": avg_shots_per_rally,
        "longest_rally": longest_rally,
        "rallies": rally_rows,
        "outcomes": outcome_counts,
        "smash_count": len(smash_shots),
        "max_smash_kmh": round(max(smash_speeds), 1) if smash_speeds else None,
        "avg_smash_kmh": round(sum(smash_speeds) / len(smash_speeds), 1) if smash_speeds else None,
        "max_shot_kmh": round(max(measured_speeds), 1) if measured_speeds else None,
        "best_shot": (
            {
                "idx": best_shot.get("idx"),
                "frame": best_shot.get("frame"),
                "time_sec": round(float(best_shot.get("frame", 0)) / max(1.0, fps), 2),
                "player_id": best_shot.get("player_id"),
                "player_name": player_map.get(best_shot.get("player_id", ""), {}).get("name", best_shot.get("player_id")),
                "shot_type": best_shot.get("shot_type"),
                "speed_kmh": best_shot.get("speed_kmh"),
            }
            if best_shot
            else None
        ),
        "total_distance_m": total_distance_all,
        "max_player_speed_mps": round(max(max_p_speeds), 2) if max_p_speeds else None,
        "shot_distribution": shot_dist_global,
        "attack_defense": {
            "attack_shots": total_attack,
            "defense_shots": total_defense,
            "attack_pct": round(100.0 * total_attack / ad_total, 1) if ad_total > 0 else None,
        },
        "players": player_stats,
        "confidence": confidence,
    }
