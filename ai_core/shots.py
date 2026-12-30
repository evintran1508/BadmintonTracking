from __future__ import annotations
import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from ai_core.court import calibrate_court
from ai_core.players import px_to_court_m, track_players_in_video
from ai_core.shot_classifier import (
    extract_multiview_shot_features,
    extract_shot_features,
    extract_v3_shot_features,
    predict_rally_shots_ml,
    predict_shot_type_ml,
)
from ai_core.shuttle import track_shuttle_in_video


def _check_racket_contact(
    f_num: int,
    sx_px: float,
    sy_px: float,
    s_court: Optional[Tuple[float, float]],
    player_frames: List[Dict[str, Any]],
    prefer_team: Optional[str] = None,
    tolerance_frames: int = 1,
    player_teams: Optional[Dict[str, str]] = None,
    allow_extended_reach: bool = False,
) -> Tuple[Optional[str], float, float, Optional[Tuple[float, float]], bool]:
    """
    Check if any player can physically reach the shuttle at (sx_px, sy_px) with their racket.
    Looks across [f_num - tolerance_frames, f_num + tolerance_frames] using both wrists & overhead reach.
    Returns (pid, eff_dist_px, norm_ratio, pos_m, is_contact).
    """
    best_pid: Optional[str] = None
    best_dist_px = 9999.0
    best_ratio = 999.0
    best_pos_m: Optional[Tuple[float, float]] = (
        (max(0.0, min(6.1, s_court[0])), max(0.0, min(13.4, s_court[1])))
        if s_court is not None
        else None
    )
    best_is_contact = False

    n_pf = len(player_frames)
    for off in range(-tolerance_frames, tolerance_frames + 1):
        target_f = f_num + off
        if target_f < 0 or target_f >= n_pf:
            continue
        p_map = player_frames[target_f].get("players", {})
        for pid, pdata in p_map.items():
            if not pdata.get("foot_court_m") and not pdata.get("foot_px") and not pdata.get("bbox_px"):
                continue
            p_team = _team_of(pid, player_teams)
            if prefer_team is not None and p_team != prefer_team:
                continue

            raw_pm = pdata.get("foot_court_m")
            pm: Optional[Tuple[float, float]] = tuple(raw_pm) if raw_pm is not None else best_pos_m
            bbox = pdata.get("bbox_px")
            foot = pdata.get("foot_px")
            if "observed_wrists" in pdata:
                wrists = list(pdata["observed_wrists"].values())
            else:
                wrists = pdata.get("wrists_px") or ([pdata["wrist_px"]] if pdata.get("wrist_px") else [])

            if bbox and len(bbox) == 4:
                x1, y1, x2, y2 = bbox
                bh = max(40.0, float(y2 - y1))
                # Use stricter 0.55*bh overhead cap on rear-view courts (avoids falling lob parallax);
                # allow extended 0.82*bh full-arm+racket reach on side/oblique views.
                ov_cap = 0.82 if allow_extended_reach else 0.55
                if sy_px < y1 - bh * ov_cap:
                    continue
                cx = (x1 + x2) * 0.5
                strike_pts: List[Tuple[float, float]] = [(cx, y1 + bh * 0.25)]
                if sy_px >= y1 - bh * (0.72 if allow_extended_reach else 0.48):
                    strike_pts.append((cx, y1 - bh * (0.22 if allow_extended_reach else 0.15)))
                if allow_extended_reach:
                    strike_pts.append((x1 - bh * 0.18, y1 + bh * 0.36))
                    strike_pts.append((x2 + bh * 0.18, y1 + bh * 0.36))
                for w_pt in wrists:
                    if w_pt and len(w_pt) >= 2:
                        wx, wy = float(w_pt[0]), float(w_pt[1])
                        strike_pts.append((wx, wy))
                        if allow_extended_reach:
                            strike_pts.append((wx + 0.34 * (wx - cx), wy + 0.34 * (wy - (y1 + bh * 0.28))))
                eff_dist = min(math.hypot(px - sx_px, py - sy_px) for px, py in strike_pts)
            elif foot:
                bh = 220.0 if (pm is not None and pm[1] >= 6.7) else 120.0
                fx, fy = foot
                eff_dist = min(
                    math.hypot(fx - sx_px, (fy - 1.05 * bh) - sy_px),
                    math.hypot(fx - sx_px, (fy - 0.70 * bh) - sy_px),
                )
            else:
                bh = 150.0
                eff_dist = 9999.0

            ratio = eff_dist / max(1.0, bh)
            # Maximum physical racket reach: arm + racket length ~ 0.85 * bh
            max_reach = max(42.0, min(150.0, 0.85 * bh))
            is_contact = (eff_dist <= max_reach) or (ratio <= 0.82)

            if ratio < best_ratio:
                best_ratio = ratio
                best_dist_px = eff_dist
                best_pid = pid
                best_pos_m = pm
                best_is_contact = is_contact

    return best_pid, best_dist_px, best_ratio, best_pos_m, best_is_contact


def _team_of(pid: str, player_teams: Optional[Dict[str, str]] = None) -> str:
    if player_teams and pid in player_teams:
        return player_teams[pid]
    return "A" if pid in ("p1", "p2") else "B"


def _find_opponent_pos_m(
    f_num: int,
    hitter_pid: str,
    to_court: Optional[Tuple[float, float]],
    player_frames: List[Dict[str, Any]],
    player_teams: Optional[Dict[str, str]] = None,
) -> Optional[Tuple[float, float]]:
    """Return opposing player foot coordinate in meters (nearest to landing target in doubles)."""
    if f_num < 0 or f_num >= len(player_frames):
        return None
    h_team = _team_of(hitter_pid, player_teams)
    cands: List[Tuple[float, float]] = []
    for pid, pdata in player_frames[f_num].get("players", {}).items():
        if _team_of(pid, player_teams) == h_team:
            continue
        raw_pm = pdata.get("foot_court_m")
        if raw_pm is not None and len(raw_pm) >= 2:
            cands.append((float(raw_pm[0]), float(raw_pm[1])))
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    if to_court is not None:
        return min(cands, key=lambda c: math.hypot(c[0] - to_court[0], c[1] - to_court[1]))
    return (sum(c[0] for c in cands) / len(cands), sum(c[1] for c in cands) / len(cands))


def _nearest_player_at_frame(
    f_num: int,
    sx_px: float,
    sy_px: float,
    s_court: Optional[Tuple[float, float]],
    player_frames: List[Dict[str, Any]],
    prefer_team: Optional[str] = None,
    player_teams: Optional[Dict[str, str]] = None,
) -> Tuple[str, float, float, Optional[Tuple[float, float]]]:
    """Return (best_pid, best_court_dist_m, best_px_dist, best_pos_m) for a shuttle position."""
    p_map = player_frames[f_num].get("players", {}) if f_num < len(player_frames) else {}
    best_pid = "p1"
    best_court_dist = 999.0
    best_px_dist = 9999.0
    best_pos_m: Optional[Tuple[float, float]] = (
        (max(0.0, min(6.1, s_court[0])), max(0.0, min(13.4, s_court[1])))
        if s_court is not None
        else None
    )
    best_combined = 9999.0
    s_court_valid = s_court is not None and (-0.8 <= s_court[0] <= 6.9) and (-1.2 <= s_court[1] <= 14.6)

    for pid, pdata in p_map.items():
        if not pdata.get("foot_court_m") and not pdata.get("foot_px") and not pdata.get("bbox_px"):
            continue
        p_team = _team_of(pid, player_teams)
        if prefer_team is not None and p_team != prefer_team:
            continue
        raw_pm = pdata.get("foot_court_m")
        pm: Optional[Tuple[float, float]] = tuple(raw_pm) if raw_pm is not None else None
        d_court = math.hypot(pm[0] - s_court[0], pm[1] - s_court[1]) if (pm is not None and s_court is not None) else 0.0
        d_px = 9999.0
        bbox = pdata.get("bbox_px")
        if bbox and len(bbox) == 4:
            x1, y1, x2, y2 = bbox
            bh = max(45.0, float(y2 - y1))
            cx, cy = (x1 + x2) * 0.5, y1 + (y2 - y1) * 0.32
            d_body = math.hypot(cx - sx_px, cy - sy_px)
            if pdata.get("wrist_px"):
                wx, wy = pdata["wrist_px"]
                d_px = min(d_body, math.hypot(wx - sx_px, wy - sy_px))
            else:
                d_px = d_body
            norm_px = (d_px / bh) * 2.0
            combined = norm_px + (d_court * 0.40 if (s_court_valid and pm is not None) else 0.0)
        else:
            if pdata.get("wrist_px"):
                wx, wy = pdata["wrist_px"]
                d_px = math.hypot(wx - sx_px, wy - sy_px)
            elif pdata.get("foot_px"):
                fx, fy = pdata["foot_px"]
                d_px = math.hypot(fx - sx_px, (fy - 55.0) - sy_px)
            combined = (d_court if pm is not None else 0.0) + min(d_px / 120.0, 2.5)

        if combined < best_combined:
            best_combined = combined
            best_court_dist = d_court
            best_px_dist = d_px
            best_pid = pid
            best_pos_m = pm
    return best_pid, best_court_dist, best_px_dist, best_pos_m


def _classify_shot_type(
    is_first_in_rally: bool,
    speed_kmh: Optional[float],
    from_m: Tuple[float, float],
    to_m: Tuple[float, float],
    early_dy_norm: float,
    v_after_30: float = 0.0,
    peak_rise_px: float = 0.0,
    flight_sec: float = 0.5,
    is_overhead: bool = True,
    frame_h: float = 720.0,
) -> Optional[str]:
    """Classify stroke into Serve, Smash, Clear, Lift, Drop, Net, or Drive using normalized kinematics."""
    if speed_kmh is None and v_after_30 <= 0.0:
        return None
    if is_first_in_rally and (speed_kmh is None or speed_kmh < 105.0):
        return "Serve"

    from_net = abs(from_m[1] - 6.7)
    to_net = abs(to_m[1] - 6.7)
    dist_m = math.hypot(to_m[0] - from_m[0], to_m[1] - from_m[1])
    crosses_or_attacks_opp = ((from_m[1] >= 6.5 and to_m[1] <= 7.2) or (from_m[1] <= 6.9 and to_m[1] >= 6.2)) and dist_m >= 2.2
    crosses_net_corridor = ((from_m[1] >= 6.5 and to_m[1] <= 7.1) or (from_m[1] <= 6.9 and to_m[1] >= 6.3)) and dist_m >= 0.8
    peak_rise_frac = peak_rise_px / max(1.0, frame_h)

    # Tight net-to-net exchange: both strike and landing stay inside the front-court service zone
    if (
        from_net <= 2.85
        and to_net <= 2.85
        and crosses_net_corridor
        and (speed_kmh is None or speed_kmh < 78.0)
        and not (is_overhead and early_dy_norm >= 3.0 and v_after_30 >= 14.5 * frame_h / 720.0)
    ):
        return "Net"

    # High lofted trajectories ascending well above impact and travelling deep are Clears / Lifts
    is_high_loft = (
        (peak_rise_frac >= 0.085 and flight_sec >= 0.55)
        or (early_dy_norm <= -8.5 and peak_rise_frac >= 0.060 and flight_sec >= 0.65)
        or (peak_rise_frac >= 0.068 and flight_sec >= 0.65 and to_net >= 2.85)
    )
    if is_high_loft and to_net >= 2.85 and (speed_kmh is None or speed_kmh < 95.0):
        if not is_overhead and from_net <= 3.1:
            return "Lift"
        return "Clear"

    # True overhead/direct Smash: fast velocity across net + downward/direct path (no high loft)
    is_direct_attack = peak_rise_frac <= 0.048 and early_dy_norm >= -4.5 and flight_sec <= 0.68
    # Image motion & court flight time resolve a steep overhead attack even when depth makes
    # lateral apparent speed in km/h an underestimate.
    fast_downward = early_dy_norm >= 2.0 and v_after_30 >= 14.5 * frame_h / 720.0
    near_to_far = to_m[1] < from_m[1] - 0.8
    ground_speed_kmh = (dist_m / max(0.05, flight_sec)) * 3.6
    fast_near_attack = near_to_far and flight_sec <= 0.58 and to_net >= 1.8 and (
        ground_speed_kmh >= 58.0 or (v_after_30 >= 14.5 * frame_h / 720.0 and early_dy_norm >= -2.5)
    )
    fast_smash = fast_downward or fast_near_attack or (
        speed_kmh is not None and (
            speed_kmh >= 92.0 or (speed_kmh >= 58.0 and early_dy_norm >= 2.0)
        )
    )
    soft_short_drop = (
        from_net >= 2.25
        and to_net <= 2.75
        and flight_sec >= 0.52
        and (speed_kmh is None or speed_kmh < 88.0)
    )
    if is_direct_attack and is_overhead and crosses_or_attacks_opp and fast_smash and not soft_short_drop:
        return "Smash"

    # Drop shot: soft/decelerated placement from mid/back court dropping near opponent's net
    if from_net >= 2.15 and to_net <= 2.80 and crosses_net_corridor and (speed_kmh is None or speed_kmh < 90.0):
        return "Drop"

    # Deep defensive clear / lift
    if to_net >= 3.6 and flight_sec >= 0.65 and (speed_kmh is None or speed_kmh < 82.0):
        if not is_overhead and from_net <= 3.1:
            return "Lift"
        return "Clear"

    return "Drive"


def _is_overhead_contact(
    f_num: int, sy_px: float, pid: Optional[str], player_frames: List[Dict[str, Any]]
) -> bool:
    """Check whether shuttle contact occurs in upper/overhead strike zone relative to shoulder/bbox."""
    if pid is None or f_num >= len(player_frames):
        return False
    pdata = player_frames[f_num].get("players", {}).get(pid)
    if not pdata:
        return False
    bbox = pdata.get("bbox_px")
    bh = max(40.0, float(bbox[3] - bbox[1])) if (bbox and len(bbox) == 4) else 150.0
    sh_y = pdata.get("shoulder_y_px")
    if sh_y is not None:
        return sy_px <= float(sh_y) + 0.08 * bh
    if bbox and len(bbox) == 4:
        return sy_px <= float(bbox[1]) + 0.42 * bh
    foot = pdata.get("foot_px")
    if foot:
        return sy_px <= float(foot[1]) - 55.0
    return False


def _is_interpolated_shuttle(sf: Dict[str, Any]) -> bool:
    return bool(sf.get("interpolated"))


def _has_step_teleport(
    shuttle_frames: List[Dict[str, Any]],
    start_f: int,
    end_f: int,
    max_step_px: float,
) -> bool:
    """Return True if any consecutive visible shuttle jump inside [start_f, end_f] exceeds max_step_px."""
    n = len(shuttle_frames)
    last_i: Optional[int] = None
    last_xy: Optional[Tuple[float, float]] = None
    for k in range(max(0, start_f), min(n, end_f + 1)):
        sf = shuttle_frames[k]
        if not (sf.get("visible") and sf.get("x_px") is not None):
            continue
        cur_xy = (float(sf["x_px"]), float(sf["y_px"]))
        if last_i is not None and last_xy is not None:
            gap = k - last_i
            if gap > 3 or math.hypot(cur_xy[0] - last_xy[0], cur_xy[1] - last_xy[1]) > max_step_px * gap:
                return True
        last_i = k
        last_xy = cur_xy
    return False


def _estimate_shuttle_speed_kmh(
    f_num: int,
    next_f: int,
    from_m: Tuple[float, float],
    to_m: Tuple[float, float],
    shuttle_frames: List[Dict[str, Any]],
    H: np.ndarray,
    H_inv: np.ndarray,
    fps: float,
    max_step_px: float = 140.0,
) -> Tuple[Optional[float], float, float]:
    """Estimate apparent launch speed at hitter depth using observed image displacement."""
    n = len(shuttle_frames)
    if fps <= 0:
        return None, 0.0, 0.0
    ym = from_m[1]
    left = H_inv @ np.array([0.0, ym, 1.0])
    right = H_inv @ np.array([6.1, ym, 1.0])
    if min(abs(left[2]), abs(right[2])) < 1e-9:
        return None, 0.0, 0.0
    width_px = np.linalg.norm(right[:2] / right[2] - left[:2] / left[2])
    if not np.isfinite(width_px) or width_px < 1:
        return None, 0.0, 0.0
    m_per_px = 6.1 / width_px
    sample_scores: List[float] = []
    local_estimates: List[float] = []
    v_px_list: List[float] = []
    spans = (2, 3, 4, 5) if fps <= 35.0 else (3, 4, 5, 6, 7)

    for base_off in (0, 1):
        bf = f_num + base_off
        if bf >= next_f or bf >= n:
            continue
        bsf = shuttle_frames[bf]
        if not (bsf.get("visible") and bsf.get("x_px") is not None) or _is_interpolated_shuttle(bsf):
            continue
        bx0, by0 = float(bsf["x_px"]), float(bsf["y_px"])
        for early_span in spans:
            ef = bf + early_span
            if ef > next_f or ef >= n:
                continue
            esf = shuttle_frames[ef]
            if not (esf.get("visible") and esf.get("x_px") is not None) or _is_interpolated_shuttle(esf):
                continue
            if _has_step_teleport(shuttle_frames, bf, ef, max_step_px):
                continue

            ex, ey = float(esf["x_px"]), float(esf["y_px"])
            d_px = math.hypot(ex - bx0, ey - by0)
            v_px_frame = d_px / early_span
            v_px_30 = v_px_frame * (fps / 30.0)
            v_px_list.append(v_px_30)
            if v_px_30 < 2.2:
                continue

            e_dt = early_span / fps
            local_estimates.append(d_px * m_per_px / e_dt * 3.6)
            sample_scores.append(min(float(bsf.get("conf", 0)), float(esf.get("conf", 0))))

    v_after_30 = max(v_px_list, default=0.0)
    if not local_estimates:
        return None, 0.0, v_after_30
    return round(float(np.median(local_estimates)), 1), round(float(np.median(sample_scores)), 3), v_after_30


def _infer_frame_height(H_inv: np.ndarray, frame_h: Optional[int]) -> float:
    if frame_h is not None and frame_h > 0:
        return float(frame_h)
    v_f = H_inv @ np.array([3.05, 0.0, 1.0], dtype=np.float64)
    v_n = H_inv @ np.array([3.05, 13.4, 1.0], dtype=np.float64)
    if min(abs(v_f[2]), abs(v_n[2])) < 1e-9:
        return 720.0
    yf = float(v_f[1] / v_f[2])
    yn = float(v_n[1] / v_n[2])
    span = abs(yn - yf)
    if span >= 80.0:
        return max(400.0, min(2160.0, span * 2.2))
    return 720.0


def _classify_shot_type_uncalibrated(
    is_first_in_rally: bool,
    is_overhead: bool,
    v_after_30: float,
    hitter_bh: float,
    peak_rise_px: float,
    early_dy_norm: float,
    flight_sec: float,
    hitter_y_frac: float,
    receiver_y_frac: float,
    frame_h: float,
) -> Optional[str]:
    """Classify shot type purely from image-space pose & shuttle kinematics (no homography)."""
    if v_after_30 <= 0.0:
        return None
    if is_first_in_rally and v_after_30 < 18.0 * (frame_h / 720.0):
        return "Serve"
    rise_frac = peak_rise_px / max(1.0, frame_h)
    v_norm_bh = v_after_30 / max(80.0, hitter_bh)
    both_near_net = (0.38 <= hitter_y_frac <= 0.66) and (0.38 <= receiver_y_frac <= 0.66)
    if both_near_net and flight_sec <= 0.58 and v_norm_bh < 0.095 and not (is_overhead and early_dy_norm >= 2.2):
        return "Net"
    if rise_frac >= 0.075 and flight_sec >= 0.55:
        return "Clear" if is_overhead else "Lift"
    if (
        is_overhead
        and rise_frac <= 0.050
        and flight_sec <= 0.65
        and (v_norm_bh >= 0.11 or (early_dy_norm >= 2.0 and v_after_30 >= 14.0 * frame_h / 720.0))
    ):
        return "Smash"
    receiver_closer_mid = abs(receiver_y_frac - 0.52) < abs(hitter_y_frac - 0.52)
    if flight_sec >= 0.48 and v_norm_bh < 0.088 and receiver_closer_mid:
        return "Drop"
    if flight_sec >= 0.68:
        return "Clear" if is_overhead else "Lift"
    return "Drive"


def _measure_launch_speed_px(
    f_num: int,
    next_f: int,
    shuttle_frames: List[Dict[str, Any]],
    fps: float,
    max_step_px: float = 140.0,
) -> float:
    n = len(shuttle_frames)
    if fps <= 0:
        return 0.0
    spans = (2, 3, 4, 5) if fps <= 35.0 else (3, 4, 5, 6, 7)
    v_px_list: List[float] = []
    for base_off in (0, 1):
        bf = f_num + base_off
        if bf >= next_f or bf >= n:
            continue
        bsf = shuttle_frames[bf]
        if not (bsf.get("visible") and bsf.get("x_px") is not None):
            continue
        bx0, by0 = float(bsf["x_px"]), float(bsf["y_px"])
        for early_span in spans:
            ef = bf + early_span
            if ef > next_f or ef >= n:
                continue
            esf = shuttle_frames[ef]
            if not (esf.get("visible") and esf.get("x_px") is not None):
                continue
            if _has_step_teleport(shuttle_frames, bf, ef, max_step_px):
                continue
            d_px = math.hypot(float(esf["x_px"]) - bx0, float(esf["y_px"]) - by0)
            v_px_list.append((d_px / early_span) * (fps / 30.0))
    return max(v_px_list, default=0.0)


def _measure_arc_metrics_px(
    f_num: int,
    next_f: int,
    shuttle_frames: List[Dict[str, Any]],
    fps: float,
) -> Tuple[float, float, float, float]:
    """Compute (end_speed_px_30, launch_dy_px_30, chord_rise_px, apex_t_frac) along [f_num, next_f]."""
    n = len(shuttle_frames)
    span_idx = max(1, next_f - f_num)
    k_launch = min(next_f, f_num + max(2, int(round(fps * 0.10))))
    k_end = max(f_num, next_f - max(2, int(round(fps * 0.12))))
    sf0 = shuttle_frames[f_num] if f_num < n else {}
    sf1 = shuttle_frames[next_f] if next_f < n else sf0
    sx0 = float(sf0["x_px"]) if sf0.get("x_px") is not None else 0.0
    sy0 = float(sf0["y_px"]) if sf0.get("y_px") is not None else 0.0
    sx1 = float(sf1["x_px"]) if sf1.get("x_px") is not None else sx0
    sy1 = float(sf1["y_px"]) if sf1.get("y_px") is not None else sy0

    launch_dy_30 = 0.0
    if k_launch < n and shuttle_frames[k_launch].get("visible") and shuttle_frames[k_launch].get("y_px") is not None:
        launch_dy_30 = ((float(shuttle_frames[k_launch]["y_px"]) - sy0) / max(1, k_launch - f_num)) * (fps / 30.0)

    end_speed_30 = 0.0
    if k_end < n and shuttle_frames[k_end].get("visible") and shuttle_frames[k_end].get("x_px") is not None:
        ed = math.hypot(sx1 - float(shuttle_frames[k_end]["x_px"]), sy1 - float(shuttle_frames[k_end]["y_px"]))
        end_speed_30 = (ed / max(1, next_f - k_end)) * (fps / 30.0)

    chord_rise = 0.0
    apex_t = 0.5
    for k in range(f_num, min(n, next_f + 1)):
        sf = shuttle_frames[k]
        if sf.get("visible") and sf.get("y_px") is not None:
            t_f = (k - f_num) / span_idx
            cy = sy0 + t_f * (sy1 - sy0)
            rise = cy - float(sf["y_px"])
            if rise > chord_rise:
                chord_rise = rise
                apex_t = t_f
    return end_speed_30, launch_dy_30, chord_rise, apex_t


def _find_opponent_px_info(
    f_num: int,
    hitter_pid: str,
    target_px: Optional[Tuple[float, float]],
    player_frames: List[Dict[str, Any]],
    player_teams: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[Tuple[float, float]], float]:
    """Return (opp_foot_px, opp_bh) for opposing player at frame f_num."""
    if f_num < 0 or f_num >= len(player_frames):
        return None, 130.0
    h_team = _team_of(hitter_pid, player_teams)
    cands: List[Tuple[Tuple[float, float], float]] = []
    for pid, pdata in player_frames[f_num].get("players", {}).items():
        if _team_of(pid, player_teams) == h_team:
            continue
        fp = pdata.get("foot_px")
        bb = pdata.get("bbox_px")
        bh = max(45.0, float(bb[3] - bb[1])) if (bb and len(bb) >= 4) else 130.0
        if fp and len(fp) >= 2:
            cands.append(((float(fp[0]), float(fp[1])), bh))
        elif bb and len(bb) >= 4:
            cands.append((((float(bb[0]) + float(bb[2])) * 0.5, float(bb[3])), bh))
    if not cands:
        return None, 130.0
    if len(cands) == 1 or target_px is None:
        return cands[0]
    return min(cands, key=lambda c: math.hypot(c[0][0] - target_px[0], c[0][1] - target_px[1]))


def detect_shots_and_rallies(
    shuttle_frames: List[Dict[str, Any]],
    player_frames: List[Dict[str, Any]],
    H: Optional[np.ndarray],
    fps: float = 30.0,
    frame_h: Optional[int] = None,
    player_teams: Optional[Dict[str, str]] = None,
    shot_classifier: Optional[Dict[str, Any]] = None,
    court_width_m: float = 6.1,
    court_length_m: float = 13.4,
    play_axis: Optional[Any] = None,
    multiview_classifier: Optional[Dict[str, Any]] = None,
    v3_classifier: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    n = len(shuttle_frames)
    vis_indices = [i for i, sf in enumerate(shuttle_frames) if sf.get("visible") and sf.get("x_px") is not None]
    if not vis_indices:
        return [], []
    if H is None and play_axis is None and player_frames:
        from ai_core.multi_view import estimate_play_axis
        raw_lists = [list(pf.get("players", {}).values()) for pf in player_frames]
        play_axis = estimate_play_axis(raw_lists, 0, int(frame_h or 0))
    ext_reach = (H is None) or (play_axis is not None and getattr(play_axis, "view_type", "rear") != "rear")

    H_inv = np.linalg.inv(H) if H is not None else None
    frame_h_est = _infer_frame_height(H_inv, frame_h) if H_inv is not None else float(frame_h or 720)
    court_w_px = 0.0
    if H_inv is not None:
        v_ml = H_inv @ np.array([0.0, 6.7, 1.0], dtype=np.float64)
        v_mr = H_inv @ np.array([6.1, 6.7, 1.0], dtype=np.float64)
        if min(abs(v_ml[2]), abs(v_mr[2])) >= 1e-9:
            court_w_px = float(np.linalg.norm(v_mr[:2] / v_mr[2] - v_ml[:2] / v_ml[2]))
    fps_scale = 30.0 / max(15.0, fps)
    max_step_px = max(55.0, min(145.0, (court_w_px * 0.34 if court_w_px >= 80.0 else frame_h_est * 0.14) * fps_scale))
    rally_gap_frames = max(36, int(fps * 1.6))
    rally_segments: List[List[int]] = [[vis_indices[0]]]
    for v_idx in vis_indices[1:]:
        prev_idx = rally_segments[-1][-1]
        if v_idx - prev_idx > rally_gap_frames or any(
            shuttle_frames[k].get("court_visible") is False for k in range(prev_idx + 1, v_idx)
        ):
            rally_segments.append([v_idx])
        else:
            rally_segments[-1].append(v_idx)

    xs = [shuttle_frames[i]["x_px"] for i in range(n)]
    ys = [shuttle_frames[i]["y_px"] for i in range(n)]
    min_shot_gap = 6 if n <= 90 else max(10, int(fps * 0.36))
    win = 2 if fps <= 35.0 else 3
    sub_rally_gap = max(75, int(round(fps * 3.2)))

    shots: List[Dict[str, Any]] = []
    rallies: List[Dict[str, Any]] = []
    score_a = 0
    score_b = 0

    for seg_vis in rally_segments:
        start_f = seg_vis[0]
        end_f = seg_vis[-1]
        if n > 90 and len(seg_vis) < 6:
            continue

        if n > 90:
            for cand_f in seg_vis[:12]:
                if cand_f < len(player_frames) and player_frames[cand_f].get("players"):
                    start_f = cand_f
                    break

        f0_sf = shuttle_frames[start_f]
        if f0_sf.get("x_px") is None:
            continue
        f0_sx, f0_sy = float(f0_sf["x_px"]), float(f0_sf["y_px"])
        f0_court = px_to_court_m(H, f0_sx, f0_sy) if H is not None else None
        serve_pid, _, _, _, is_srv_contact = _check_racket_contact(
            start_f, f0_sx, f0_sy, f0_court, player_frames, tolerance_frames=1, player_teams=player_teams,
            allow_extended_reach=ext_reach,
        )
        if not is_srv_contact:
            for f_cand in range(start_f, min(start_f + 3, end_f)):
                sf_c = shuttle_frames[f_cand]
                if sf_c.get("visible") and sf_c.get("x_px") is not None:
                    sc_x, sc_y = float(sf_c["x_px"]), float(sf_c["y_px"])
                    sc_court = px_to_court_m(H, sc_x, sc_y) if H is not None else None
                    c_pid, _, _, _, c_is_contact = _check_racket_contact(
                        f_cand, sc_x, sc_y, sc_court, player_frames, tolerance_frames=0,
                        allow_extended_reach=ext_reach,
                    )
                    if c_is_contact:
                        start_f = f_cand
                        serve_pid = c_pid
                        is_srv_contact = True
                        break


        # Collect kinematic candidates for NMS peak localization
        candidates: List[Dict[str, Any]] = []
        for idx in range(max(win, start_f + win), min(n - win, end_f - win + 1)):
            if not (
                shuttle_frames[idx - win]["visible"]
                and shuttle_frames[idx]["visible"]
                and shuttle_frames[idx + win]["visible"]
            ):
                continue
            dx_prev = float(xs[idx] - xs[idx - win])
            dy_prev = float(ys[idx] - ys[idx - win])
            dx_next = float(xs[idx + win] - xs[idx])
            dy_next = float(ys[idx + win] - ys[idx])
            v_before_30 = (math.hypot(dx_prev, dy_prev) / win) * (fps / 30.0)
            v_after_30 = (math.hypot(dx_next, dy_next) / win) * (fps / 30.0)

            if n > 90:
                if v_before_30 < 2.2 and v_after_30 < 2.2:
                    continue
                if _has_step_teleport(shuttle_frames, idx - win, idx + win, max_step_px):
                    continue
                post_interp = all(_is_interpolated_shuttle(shuttle_frames[k]) for k in range(idx, idx + win + 1))
                if post_interp and v_before_30 < 3.5:
                    continue
                if idx < len(player_frames) and not player_frames[idx].get("players"):
                    continue

            y_rev = dy_prev * dy_next < 0 and (abs(dy_prev) + abs(dy_next)) > 5.0
            x_rev = dx_prev * dx_next < 0 and (abs(dx_prev) + abs(dx_next)) > 10.0
            surge = v_after_30 >= 13.0 and v_after_30 >= 1.55 * max(v_before_30, 1.0)
            norm_p = math.hypot(dx_prev, dy_prev)
            norm_n = math.hypot(dx_next, dy_next)
            deflection = False
            deflection_deg = 0.0
            if norm_p > 4.0 and norm_n > 4.0:
                cos_t = max(-1.0, min(1.0, (dx_prev * dx_next + dy_prev * dy_next) / (norm_p * norm_n)))
                deflection_deg = math.degrees(math.acos(cos_t))
                deflection = deflection_deg >= 32.0 and max(v_before_30, v_after_30) >= 8.0

            if not (y_rev or x_rev or surge or deflection):
                continue

            sx_px, sy_px = float(xs[idx]), float(ys[idx])
            s_court = px_to_court_m(H, sx_px, sy_px) if H is not None else None

            # Reject mid-air lob apexes caused by gravity without tight racket contact
            if (
                n > 90
                and dy_prev < 0
                and dy_next > 0
                and dx_prev * dx_next >= 0
                and v_after_30 < 10.5
                and v_after_30 <= 1.25 * max(v_before_30, 1.0)
            ):
                _ap_pid, _, ap_ratio, _, ap_contact = _check_racket_contact(idx, sx_px, sy_px, s_court, player_frames)
                if not ap_contact or ap_ratio > 0.55:
                    continue

            if (
                idx >= 1
                and idx + 1 < n
                and shuttle_frames[idx - 1]["visible"]
                and shuttle_frames[idx + 1]["visible"]
            ):
                vx0, vy0 = float(xs[idx] - xs[idx - 1]), float(ys[idx] - ys[idx - 1])
                vx1, vy1 = float(xs[idx + 1] - xs[idx]), float(ys[idx + 1] - ys[idx])
                local_accel_1f = math.hypot(vx1 - vx0, vy1 - vy0) * (fps / 30.0)
            else:
                local_accel_1f = 0.5 * math.hypot(dx_next / win - dx_prev / win, dy_next / win - dy_prev / win) * (fps / 30.0)
            surge_bonus = max(0.0, v_after_30 - v_before_30) * 1.2 if surge else 0.0
            direction_change = 2.0 * min(v_before_30, v_after_30) * math.sin(math.radians(deflection_deg) / 2.0)
            impact_score = local_accel_1f + direction_change + surge_bonus

            candidates.append(
                {
                    "idx": idx,
                    "score": impact_score,
                    "sx_px": sx_px,
                    "sy_px": sy_px,
                    "s_court": s_court,
                    "dy_next": dy_next,
                }
            )

        # NMS peak localization over clusters separated by min_shot_gap
        clusters: List[List[Dict[str, Any]]] = []
        previous_side = None
        for c in candidates:
            idx = c["idx"]
            side = None
            is_1f_mid = (
                0 < idx < n - 1
                and not _is_interpolated_shuttle(shuttle_frames[idx - 1])
                and not _is_interpolated_shuttle(shuttle_frames[idx + 1])
            )
            if not _is_interpolated_shuttle(shuttle_frames[idx]) or is_1f_mid:
                # Use exact-frame contact to separate a quick return from the
                # outgoing hit. The wider pose window can see both players.
                nearby = []
                for team in ("A", "B"):
                    pid, _, reach, _, contact = _check_racket_contact(
                        idx, c["sx_px"], c["sy_px"], c["s_court"], player_frames,
                        prefer_team=team, tolerance_frames=0, player_teams=player_teams,
                    )
                    if contact and pid and player_frames[idx]["players"][pid].get("bbox_px"):
                        nearby.append((reach, team))
                if len(nearby) == 1:
                    side = nearby[0][1]
                elif len(nearby) == 2 and nearby[0][0] != nearby[1][0]:
                    side = min(nearby)[1]
            c["side"] = side
            new_side = side and previous_side and side != previous_side
            if not clusters or idx - clusters[-1][-1]["idx"] >= min_shot_gap or new_side:
                clusters.append([c])
                previous_side = side
            else:
                clusters[-1].append(c)
                previous_side = side or previous_side

        keep_start = is_srv_contact
        shot_frames: List[int] = [start_f] if keep_start else []
        shot_pids: Dict[int, Tuple[str, Tuple[float, float]]] = {}
        if keep_start:
            _, _, _, srv_pos_m = _nearest_player_at_frame(
                start_f, f0_sx, f0_sy, f0_court, player_frames, player_teams=player_teams
            )
            shot_pids[start_f] = (serve_pid, srv_pos_m)
        last_team: Optional[str] = _team_of(serve_pid, player_teams) if keep_start else None

        for cl in clusters:
            # Evaluate cluster candidates sorted descending by impact_score so peak frame with contact wins
            chosen_c: Optional[Dict[str, Any]] = None
            chosen_attr: Optional[Tuple[str, Tuple[float, float]]] = None
            for cand in sorted(cl, key=lambda x: x["score"], reverse=True):
                c_idx = cand["idx"]
                separate_return = cand["side"] is not None and last_team is not None and cand["side"] != last_team
                required_gap = 2 * win + 1 if separate_return else min_shot_gap
                if shot_frames and c_idx - shot_frames[-1] < required_gap:
                    continue
                sx_px, sy_px, s_court = cand["sx_px"], cand["sy_px"], cand["s_court"]
                gap_prev = (c_idx - shot_frames[-1]) if shot_frames else 999

                if last_team is None:
                    any_pid, _, _, any_pos, any_contact = _check_racket_contact(
                        c_idx, sx_px, sy_px, s_court, player_frames, player_teams=player_teams,
                        allow_extended_reach=ext_reach,
                    )
                    if any_contact and any_pid is not None:
                        chosen_c = cand
                        chosen_attr = (any_pid, any_pos)
                        break
                    continue

                opp_team = "B" if last_team == "A" else "A"
                if cand["side"] in (None, opp_team):
                    opp_pid, _, _, opp_pos, opp_contact = _check_racket_contact(
                        c_idx, sx_px, sy_px, s_court, player_frames, prefer_team=opp_team,
                        tolerance_frames=1, player_teams=player_teams, allow_extended_reach=ext_reach,
                    )
                    if opp_contact and opp_pid is not None:
                        chosen_c = cand
                        chosen_attr = (opp_pid, opp_pos)
                        break

                # Allow missed intermediate shot recovery only across wide >=2.5s gap
                if gap_prev >= int(fps * 2.5):
                    any_pid, _, _, any_pos, any_contact = _check_racket_contact(c_idx, sx_px, sy_px, s_court, player_frames)
                    if any_contact and any_pid is not None:
                        chosen_c = cand
                        chosen_attr = (any_pid, any_pos)
                        break

            if chosen_c is not None and chosen_attr is not None:
                c_pid, c_pos = chosen_attr
                shot_frames.append(chosen_c["idx"])
                shot_pids[chosen_c["idx"]] = (c_pid, c_pos)
                last_team = _team_of(c_pid, player_teams)

        if not shot_frames:
            continue

        seg_shots: List[Dict[str, Any]] = []
        for s_in_seg, f_num in enumerate(shot_frames):
            sf = shuttle_frames[f_num]
            sx_px, sy_px = float(sf["x_px"]), float(sf["y_px"])
            best_pid, best_pos_m = shot_pids[f_num]

            next_f = shot_frames[s_in_seg + 1] if s_in_seg + 1 < len(shot_frames) else end_f
            next_sf = shuttle_frames[next_f]
            next_sx, next_sy = float(next_sf["x_px"]), float(next_sf["y_px"])

            hitter_data = player_frames[f_num].get("players", {}).get(best_pid, {}) if f_num < len(player_frames) else {}
            h_bbox = hitter_data.get("bbox_px")
            hitter_bh = max(40.0, float(h_bbox[3] - h_bbox[1])) if (h_bbox and len(h_bbox) >= 4) else 150.0
            h_foot = hitter_data.get("foot_px")
            hitter_y_frac = float(h_foot[1]) / max(1.0, frame_h_est) if h_foot else sy_px / max(1.0, frame_h_est)
            receiver_y_frac = next_sy / max(1.0, frame_h_est)
            if s_in_seg + 1 < len(shot_frames) and next_f < len(player_frames):
                next_pid_key = shot_pids[next_f][0]
                rec_foot = player_frames[next_f].get("players", {}).get(next_pid_key, {}).get("foot_px")
                if rec_foot:
                    receiver_y_frac = float(rec_foot[1]) / max(1.0, frame_h_est)

            if H is not None and H_inv is not None and best_pos_m is not None:
                raw_to = px_to_court_m(H, next_sx, next_sy)
                if s_in_seg + 1 < len(shot_frames):
                    _next_pid, next_pos_m = shot_pids[next_f]
                    if next_pos_m is not None:
                        to_x = (
                            raw_to[0]
                            if (-0.4 <= raw_to[0] <= 6.5 and abs(raw_to[0] - next_pos_m[0]) <= 2.0)
                            else next_pos_m[0]
                        )
                        to_court: Optional[Tuple[float, float]] = (to_x, next_pos_m[1])
                    else:
                        to_court = raw_to
                else:
                    if -2.5 <= raw_to[0] <= 8.5 and -2.5 <= raw_to[1] <= 15.5:
                        to_court = (
                            round(max(-0.5, min(6.6, raw_to[0])), 2),
                            round(max(-0.5, min(13.9, raw_to[1])), 2),
                        )
                    else:
                        _, _, _, end_pos_m = _nearest_player_at_frame(
                            end_f, next_sx, next_sy, raw_to, player_frames
                        )
                        to_court = end_pos_m

                speed_kmh, conf, v_after_30 = _estimate_shuttle_speed_kmh(
                    f_num, next_f, best_pos_m, to_court, shuttle_frames, H, H_inv, fps, max_step_px=max_step_px
                )
            else:
                to_court = None
                speed_kmh = None
                conf = 0.0
                v_after_30 = _measure_launch_speed_px(f_num, next_f, shuttle_frames, fps, max_step_px=max_step_px)

            dt_early = max(2, min(5, next_f - f_num))
            idx_e = min(n - 1, f_num + dt_early)
            raw_early_dy_norm = (
                ((float(ys[idx_e]) - sy_px) / max(1, idx_e - f_num)) * (fps / 30.0)
                if shuttle_frames[idx_e].get("visible") and ys[idx_e] is not None
                else 0.0
            )
            arc_end = max(f_num + 1, f_num + int((next_f - f_num) * 0.72))
            arc_ks = [
                k
                for k in range(f_num, min(n, arc_end + 1))
                if shuttle_frames[k].get("visible") and ys[k] is not None
            ]
            arc_ys = [float(ys[k]) for k in arc_ks]
            if best_pos_m is not None and to_court is not None:
                is_near_to_far = to_court[1] < best_pos_m[1] - 0.8
            else:
                is_near_to_far = receiver_y_frac < hitter_y_frac - 0.06
            if is_near_to_far and arc_ks:
                # Near-to-far shots travel upward in image-Y; measure loft relative to launch-to-target chord
                end_k = next_f if (shuttle_frames[next_f].get("visible") and ys[next_f] is not None) else arc_ks[-1]
                sy_end = float(ys[end_k]) if (end_k < n and ys[end_k] is not None) else sy_px
                span_k = max(1, end_k - f_num)
                peak_rise_px = max(
                    0.0,
                    max(
                        (sy_px + ((k - f_num) / span_k) * (sy_end - sy_px)) - float(ys[k])
                        for k in arc_ks
                    ),
                )
                if shuttle_frames[idx_e].get("visible") and ys[idx_e] is not None:
                    chord_y_e = sy_px + ((idx_e - f_num) / span_k) * (sy_end - sy_px)
                    early_dy_norm = ((float(ys[idx_e]) - chord_y_e) / max(1, idx_e - f_num)) * (fps / 30.0)
                else:
                    early_dy_norm = 0.0
            else:
                peak_rise_px = max(0.0, sy_px - min(arc_ys)) if arc_ys else 0.0
                early_dy_norm = raw_early_dy_norm
            flight_sec = max(0.05, (next_f - f_num) / fps)
            is_overhead = _is_overhead_contact(f_num, sy_px, best_pid, player_frames)

            opp_pos_m = (
                _find_opponent_pos_m(f_num, best_pid, to_court, player_frames, player_teams=player_teams)
                if (H is not None and to_court is not None)
                else None
            )
            opp_foot_px, opp_bh = _find_opponent_px_info(
                f_num, best_pid, (next_sx, next_sy), player_frames, player_teams=player_teams
            )
            recv_foot_px: Optional[Tuple[float, float]] = None
            if s_in_seg + 1 < len(shot_frames) and next_f < len(player_frames):
                np_key = shot_pids[next_f][0]
                rf_val = player_frames[next_f].get("players", {}).get(np_key, {}).get("foot_px")
                if rf_val and len(rf_val) >= 2:
                    recv_foot_px = (float(rf_val[0]), float(rf_val[1]))
            end_v_30, launch_dy_30, chord_rise_px, apex_t_frac = _measure_arc_metrics_px(
                f_num, next_f, shuttle_frames, fps
            )
            h_foot_tup = (float(h_foot[0]), float(h_foot[1])) if (h_foot and len(h_foot) >= 2) else None
            if H is not None and best_pos_m is not None and to_court is not None:
                shot_type = _classify_shot_type(
                    False,
                    speed_kmh,
                    best_pos_m,
                    to_court,
                    early_dy_norm,
                    v_after_30=v_after_30,
                    peak_rise_px=peak_rise_px,
                    flight_sec=flight_sec,
                    is_overhead=is_overhead,
                    frame_h=frame_h_est,
                )
            else:
                shot_type = _classify_shot_type_uncalibrated(
                    False,
                    is_overhead,
                    v_after_30,
                    hitter_bh,
                    chord_rise_px,
                    launch_dy_30,
                    flight_sec,
                    hitter_y_frac,
                    receiver_y_frac,
                    frame_h_est,
                )

            seg_shots.append(
                {
                    "idx": 0,
                    "rally_id": 0,
                    "frame": f_num,
                    "player_id": best_pid,
                    "shot_type": shot_type,
                    "speed_kmh": speed_kmh,
                    "speed_confidence": conf,
                    "from_court_m": [round(best_pos_m[0], 2), round(best_pos_m[1], 2)] if best_pos_m is not None else None,
                    "to_court_m": [round(to_court[0], 2), round(to_court[1], 2)] if to_court is not None else None,
                    "contact_px": [round(sx_px, 1), round(sy_px, 1)],
                    "landing_px": [round(next_sx, 1), round(next_sy, 1)],
                    "is_attack": shot_type in ("Smash", "Drop", "Net"),
                    "_v_after_30": v_after_30,
                    "_end_v_30": end_v_30,
                    "_launch_dy_30": launch_dy_30,
                    "_chord_rise_px": chord_rise_px,
                    "_apex_t_frac": apex_t_frac,
                    "_peak_rise_px": peak_rise_px,
                    "_flight_sec": flight_sec,
                    "_early_dy_norm": early_dy_norm,
                    "_is_overhead": is_overhead,
                    "_hitter_bh": hitter_bh,
                    "_hitter_foot_px": h_foot_tup,
                    "_opp_foot_px": opp_foot_px,
                    "_opp_bh": opp_bh,
                    "_recv_foot_px": recv_foot_px,
                    "_hitter_y_frac": hitter_y_frac,
                    "_receiver_y_frac": receiver_y_frac,
                    "_opp_pos_m": [opp_pos_m[0], opp_pos_m[1]] if opp_pos_m is not None else None,
                }
            )

        # Sub-split into distinct rallies when consecutive shots are separated by >3.2s
        # or when a wide missed-contact gap caused the same team to appear twice in a row.
        sub_groups: List[List[Dict[str, Any]]] = [[seg_shots[0]]]
        if n > 90:
            for sh_item in seg_shots[1:]:
                prev_item = sub_groups[-1][-1]
                same_team_gap = (
                    _team_of(sh_item["player_id"], player_teams) == _team_of(prev_item["player_id"], player_teams)
                    and (sh_item["frame"] - prev_item["frame"]) >= int(fps * 2.0)
                )
                if sh_item["frame"] - prev_item["frame"] > sub_rally_gap or same_team_gap:
                    sub_groups.append([sh_item])
                else:
                    sub_groups[-1].append(sh_item)
        else:
            sub_groups = [seg_shots]

        for sub_idx, sub_shots in enumerate(sub_groups):
            first_s = sub_shots[0]
            if first_s["from_court_m"] is not None and first_s["to_court_m"] is not None:
                first_dist = math.hypot(
                    first_s["to_court_m"][0] - first_s["from_court_m"][0],
                    first_s["to_court_m"][1] - first_s["from_court_m"][1],
                )
            else:
                first_dist = 2.0
            if n > 90 and len(sub_shots) == 1 and first_s.get("speed_kmh") is None and first_dist < 1.5:
                continue

            # Classify opening shot as Serve only if non-overhead and rally started cleanly (not mid-flight)
            resumes_after_cut = sub_idx == 0 and any(
                sf.get("court_visible") is False
                for sf in shuttle_frames[max(0, start_f - rally_gap_frames):start_f]
            )
            is_clean_serve = (sub_idx > 0 or keep_start) and not (first_s["_is_overhead"] or resumes_after_cut)
            if first_s["from_court_m"] is not None and first_s["to_court_m"] is not None:
                if is_clean_serve:
                    first_s["shot_type"] = _classify_shot_type(
                        True,
                        first_s["speed_kmh"],
                        tuple(first_s["from_court_m"]),
                        tuple(first_s["to_court_m"]),
                        first_s["_early_dy_norm"],
                        v_after_30=first_s["_v_after_30"],
                        peak_rise_px=first_s["_peak_rise_px"],
                        flight_sec=first_s["_flight_sec"],
                        is_overhead=first_s["_is_overhead"],
                        frame_h=frame_h_est,
                    )
                elif shot_classifier is None:
                    first_s["shot_type"] = _classify_shot_type(
                        False,
                        first_s["speed_kmh"],
                        tuple(first_s["from_court_m"]),
                        tuple(first_s["to_court_m"]),
                        first_s["_early_dy_norm"],
                        v_after_30=first_s["_v_after_30"],
                        peak_rise_px=first_s["_peak_rise_px"],
                        flight_sec=first_s["_flight_sec"],
                        is_overhead=first_s["_is_overhead"],
                        frame_h=frame_h_est,
                    )
            else:
                first_s["shot_type"] = _classify_shot_type_uncalibrated(
                    is_clean_serve,
                    first_s["_is_overhead"],
                    first_s["_v_after_30"],
                    first_s["_hitter_bh"],
                    first_s["_peak_rise_px"],
                    first_s["_early_dy_norm"],
                    first_s["_flight_sec"],
                    first_s["_hitter_y_frac"],
                    first_s["_receiver_y_frac"],
                    frame_h_est,
                )
            first_s["is_attack"] = first_s["shot_type"] in ("Smash", "Drop", "Net")

            # Run full-rally sequence ML classification (ShotSeqNet BiGRU + HGB v2) with opponent context
            # Version 3 unified 50D fused sequence classification (uses court meters when H is present)
            if v3_classifier is not None and play_axis is not None:
                v3_rows: List[np.ndarray] = []
                v3_idxs: List[int] = []
                v3_allow: List[bool] = []
                for idx_r, s_item in enumerate(sub_shots):
                    fs = float(s_item["_flight_sec"])
                    if not (0.14 <= fs <= 2.6):
                        continue
                    prev_s = sub_shots[idx_r - 1] if idx_r > 0 else None
                    prev_bh = max(45.0, 0.5 * (float(prev_s["_hitter_bh"]) + float(prev_s["_opp_bh"]))) if prev_s else 120.0
                    fm = s_item.get("from_court_m")
                    tm = s_item.get("to_court_m")
                    has_cm = (H is not None and fm is not None and tm is not None)
                    prev_from = tuple(prev_s["from_court_m"]) if (has_cm and prev_s and prev_s.get("from_court_m")) else None
                    prev_to = tuple(prev_s["to_court_m"]) if (has_cm and prev_s and prev_s.get("to_court_m")) else None
                    opp_raw = s_item.get("_opp_pos_m")
                    opp_tup = (float(opp_raw[0]), float(opp_raw[1])) if (has_cm and opp_raw is not None) else None
                    is_srv_slot = idx_r == 0 and is_clean_serve
                    v3_rows.append(
                        extract_v3_shot_features(
                            start_px=tuple(s_item["contact_px"]),
                            end_px=tuple(s_item["landing_px"]),
                            flight_sec=fs,
                            is_overhead=bool(s_item["_is_overhead"]),
                            hitter_foot_px=s_item.get("_hitter_foot_px"),
                            hitter_bh=float(s_item["_hitter_bh"]),
                            opp_foot_px=s_item.get("_opp_foot_px"),
                            opp_bh=float(s_item["_opp_bh"]),
                            next_hitter_foot_px=s_item.get("_recv_foot_px"),
                            play_axis=play_axis,
                            launch_speed_px_30=float(s_item["_v_after_30"]),
                            end_speed_px_30=float(s_item["_end_v_30"]),
                            launch_dy_px_30=float(s_item["_launch_dy_30"]),
                            chord_rise_px=float(s_item["_chord_rise_px"]),
                            apex_t_frac=float(s_item["_apex_t_frac"]),
                            fps=fps,
                            is_first_in_rally=is_srv_slot,
                            shot_index_in_rally=idx_r,
                            prev_is_overhead=bool(prev_s["_is_overhead"]) if prev_s else None,
                            prev_flight_sec=float(prev_s["_flight_sec"]) if prev_s else None,
                            prev_peak_rise_bh=(float(prev_s["_chord_rise_px"]) / prev_bh) if prev_s else None,
                            from_m=(float(fm[0]), float(fm[1])) if has_cm else None,
                            to_m=(float(tm[0]), float(tm[1])) if has_cm else None,
                            hitter_m=(float(fm[0]), float(fm[1])) if has_cm else None,
                            opp_m=opp_tup,
                            prev_from_m=prev_from,
                            prev_to_m=prev_to,
                            court_width_m=court_width_m,
                            court_length_m=court_length_m,
                        )
                    )
                    v3_idxs.append(idx_r)
                    v3_allow.append(is_srv_slot)
                if v3_rows:
                    v3_preds = predict_rally_shots_ml(v3_classifier, np.vstack(v3_rows), allow_serve_mask=v3_allow)
                    for pos_i, idx_r in enumerate(v3_idxs):
                        ml_lbl, ml_conf = v3_preds[pos_i]
                        s_item = sub_shots[idx_r]
                        if idx_r == 0 and is_clean_serve and (s_item["speed_kmh"] is None or s_item["speed_kmh"] < 105.0) and float(s_item["_v_after_30"]) < 18.0 * (frame_h_est / 720.0):
                            s_item["shot_type"] = "Serve"
                        elif ml_conf >= 0.36:
                            s_item["shot_type"] = ml_lbl
                        s_item["is_attack"] = s_item["shot_type"] in ("Smash", "Drop", "Net")
            elif H is not None and shot_classifier is not None:
                net_y_m = court_length_m * 0.5
                valid_ml_indices: List[int] = []
                seq_feat_rows: List[np.ndarray] = []
                allow_srv_mask: List[bool] = []
                for idx_r, s_item in enumerate(sub_shots):
                    fm = s_item.get("from_court_m")
                    tm = s_item.get("to_court_m")
                    fs = float(s_item["_flight_sec"])
                    if fm is None or tm is None or not (0.15 <= fs <= 2.6):
                        continue
                    if (fm[1] < net_y_m) == (tm[1] < net_y_m):
                        continue
                    prev_s = sub_shots[idx_r - 1] if idx_r > 0 else None
                    prev_from = tuple(prev_s["from_court_m"]) if (prev_s and prev_s.get("from_court_m")) else None
                    prev_to = tuple(prev_s["to_court_m"]) if (prev_s and prev_s.get("to_court_m")) else None
                    prev_fs = float(prev_s["_flight_sec"]) if prev_s else None
                    prev_oh = bool(prev_s["_is_overhead"]) if prev_s else None
                    opp_raw = s_item.get("_opp_pos_m")
                    opp_tup = (float(opp_raw[0]), float(opp_raw[1])) if opp_raw is not None else None
                    is_srv_slot = idx_r == 0 and is_clean_serve
                    seq_feat_rows.append(
                        extract_shot_features(
                            from_m=(float(fm[0]), float(fm[1])),
                            to_m=(float(tm[0]), float(tm[1])),
                            flight_sec=fs,
                            is_overhead=bool(s_item["_is_overhead"]),
                            court_width_m=court_width_m,
                            court_length_m=court_length_m,
                            prev_from_m=prev_from,
                            prev_to_m=prev_to,
                            prev_flight_sec=prev_fs,
                            prev_is_overhead=prev_oh,
                            is_first_in_rally=is_srv_slot,
                            shot_index_in_rally=idx_r,
                            hitter_m=(float(fm[0]), float(fm[1])),
                            opp_m=opp_tup,
                        )
                    )
                    valid_ml_indices.append(idx_r)
                    allow_srv_mask.append(is_srv_slot)

                if seq_feat_rows:
                    preds = predict_rally_shots_ml(
                        shot_classifier,
                        np.vstack(seq_feat_rows),
                        allow_serve_mask=allow_srv_mask,
                    )
                    for pos_i, idx_r in enumerate(valid_ml_indices):
                        ml_lbl, ml_conf = preds[pos_i]
                        s_item = sub_shots[idx_r]
                        if idx_r == 0 and is_clean_serve and (s_item["speed_kmh"] is None or s_item["speed_kmh"] < 105.0):
                            s_item["shot_type"] = "Serve"
                        elif ml_conf >= 0.40:
                            s_item["shot_type"] = ml_lbl
                        s_item["is_attack"] = s_item["shot_type"] in ("Smash", "Drop", "Net")

            # Multi-view 28D sequence classification fallback when V3 is unavailable
            if v3_classifier is None and H is None and multiview_classifier is not None and play_axis is not None:
                mv_rows: List[np.ndarray] = []
                mv_idxs: List[int] = []
                mv_allow: List[bool] = []
                for idx_r, s_item in enumerate(sub_shots):
                    fs = float(s_item["_flight_sec"])
                    if not (0.14 <= fs <= 2.6):
                        continue
                    prev_s = sub_shots[idx_r - 1] if idx_r > 0 else None
                    prev_bh = max(45.0, 0.5 * (float(prev_s["_hitter_bh"]) + float(prev_s["_opp_bh"]))) if prev_s else 120.0
                    is_srv_slot = idx_r == 0 and is_clean_serve
                    mv_rows.append(
                        extract_multiview_shot_features(
                            start_px=tuple(s_item["contact_px"]),
                            end_px=tuple(s_item["landing_px"]),
                            flight_sec=fs,
                            is_overhead=bool(s_item["_is_overhead"]),
                            hitter_foot_px=s_item.get("_hitter_foot_px"),
                            hitter_bh=float(s_item["_hitter_bh"]),
                            opp_foot_px=s_item.get("_opp_foot_px"),
                            opp_bh=float(s_item["_opp_bh"]),
                            next_hitter_foot_px=s_item.get("_recv_foot_px"),
                            play_axis=play_axis,
                            launch_speed_px_30=float(s_item["_v_after_30"]),
                            end_speed_px_30=float(s_item["_end_v_30"]),
                            launch_dy_px_30=float(s_item["_launch_dy_30"]),
                            chord_rise_px=float(s_item["_chord_rise_px"]),
                            apex_t_frac=float(s_item["_apex_t_frac"]),
                            fps=fps,
                            is_first_in_rally=is_srv_slot,
                            shot_index_in_rally=idx_r,
                            prev_is_overhead=bool(prev_s["_is_overhead"]) if prev_s else None,
                            prev_flight_sec=float(prev_s["_flight_sec"]) if prev_s else None,
                            prev_peak_rise_bh=(float(prev_s["_chord_rise_px"]) / prev_bh) if prev_s else None,
                        )
                    )
                    mv_idxs.append(idx_r)
                    mv_allow.append(is_srv_slot)
                if mv_rows:
                    mv_preds = predict_rally_shots_ml(multiview_classifier, np.vstack(mv_rows), allow_serve_mask=mv_allow)
                    for pos_i, idx_r in enumerate(mv_idxs):
                        ml_lbl, ml_conf = mv_preds[pos_i]
                        s_item = sub_shots[idx_r]
                        if idx_r == 0 and is_clean_serve and float(s_item["_v_after_30"]) < 18.0 * (frame_h_est / 720.0):
                            s_item["shot_type"] = "Serve"
                        elif ml_conf >= 0.38:
                            s_item["shot_type"] = ml_lbl
                        s_item["is_attack"] = s_item["shot_type"] in ("Smash", "Drop", "Net")

            rally_id = len(rallies) + 1
            for s_obj in sub_shots:
                for tmp_k in (
                    "_v_after_30", "_end_v_30", "_launch_dy_30", "_chord_rise_px", "_apex_t_frac",
                    "_peak_rise_px", "_flight_sec", "_early_dy_norm", "_is_overhead",
                    "_hitter_bh", "_hitter_foot_px", "_opp_foot_px", "_opp_bh", "_recv_foot_px",
                    "_hitter_y_frac", "_receiver_y_frac", "_opp_pos_m",
                ):
                    s_obj.pop(tmp_k, None)
                s_obj["idx"] = len(shots) + 1
                s_obj["rally_id"] = rally_id
                shots.append(s_obj)

            last_shot = sub_shots[-1]
            last_pid = last_shot["player_id"]
            last_t = _team_of(last_pid, player_teams)
            if last_shot["from_court_m"] is not None and last_shot["to_court_m"] is not None:
                end_x, end_y = last_shot["to_court_m"]
                hitter_near = float(last_shot["from_court_m"][1]) >= 6.7
                in_width = -0.25 <= end_x <= 6.35
                if last_shot.get("shot_type") == "Smash":
                    winner_team = last_t
                else:
                    if hitter_near:
                        landed_opponent_in = in_width and (-0.25 <= end_y <= 6.85)
                    else:
                        landed_opponent_in = in_width and (6.55 <= end_y <= 13.65)
                    winner_team = last_t if landed_opponent_in else ("B" if last_t == "A" else "A")
            else:
                winner_team = last_t if last_shot.get("shot_type") == "Smash" else None
            if sub_idx == len(sub_groups) - 1 and any(
                sf.get("court_visible") is False for sf in shuttle_frames[end_f + 1:end_f + 1 + rally_gap_frames]
            ):
                winner_team = None
            if winner_team == "A":
                score_a += 1
            elif winner_team == "B":
                score_b += 1

            r_start = start_f if sub_idx == 0 else sub_shots[0]["frame"]
            r_end = end_f if sub_idx == len(sub_groups) - 1 else min(end_f, sub_shots[-1]["frame"] + int(round(fps * 1.2)))
            rallies.append(
                {
                    "id": rally_id,
                    "start_frame": r_start,
                    "end_frame": r_end,
                    "shot_count": len(sub_shots),
                    "winner_team": winner_team,
                    "score_after": [score_a, score_b],
                }
            )

    return shots, rallies


def evaluate_shots(pred_shots: List[Dict[str, Any]], gt_shots: List[Dict[str, Any]], tol_frames: int = 5) -> Dict[str, Any]:
    """Match annotated contacts one to one, then evaluate identity and label separately."""
    from scipy.optimize import linear_sum_assignment

    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    if pred_shots and gt_shots:
        distances = np.abs(
            np.array([s["frame"] for s in pred_shots])[:, None]
            - np.array([s["frame"] for s in gt_shots])[None, :]
        )
        invalid_cost = (min(len(pred_shots), len(gt_shots)) + 1) * (tol_frames + 1)
        rows, columns = linear_sum_assignment(np.where(distances <= tol_frames, distances, invalid_cost))
        pairs = [(pred_shots[r], gt_shots[c]) for r, c in zip(rows, columns) if distances[r, c] <= tol_frames]

    def ratio(numerator: int, denominator: int) -> Optional[float]:
        return round(numerator / denominator, 4) if denominator else None

    speed_diffs = [
        abs(pred["speed_kmh"] - gt["gt_speed_kmh"]) for pred, gt in pairs
        if pred.get("speed_kmh") is not None and gt.get("gt_speed_kmh") is not None
    ]
    named_pairs = [(pred, gt) for pred, gt in pairs if gt.get("player_id")]
    confusion: Dict[str, Dict[str, int]] = {}
    for pred, gt in pairs:
        if gt.get("shot_type"):
            row = confusion.setdefault(gt["shot_type"], {})
            label = pred.get("shot_type") or "Unknown"
            row[label] = row.get(label, 0) + 1
    smash_tp = confusion.get("Smash", {}).get("Smash", 0)
    types_complete = bool(gt_shots) and all(s.get("shot_type") for s in gt_shots)
    return {
        "precision": ratio(len(pairs), len(pred_shots)) if gt_shots and pred_shots else (0.0 if gt_shots else None),
        "recall": ratio(len(pairs), len(gt_shots)),
        "mean_speed_diff_kmh": round(sum(speed_diffs) / len(speed_diffs), 2) if speed_diffs else None,
        "player_accuracy_on_matched_hits": ratio(
            sum(pred.get("player_id") == gt["player_id"] for pred, gt in named_pairs), len(named_pairs)
        ),
        "shot_type_confusion": confusion,
        "smash_precision": ratio(smash_tp, sum(s.get("shot_type") == "Smash" for s in pred_shots)) if types_complete else None,
        "smash_recall": ratio(smash_tp, sum(s.get("shot_type") == "Smash" for s in gt_shots)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect badminton shots and estimate shuttle speeds.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--calib", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights-dir", default=None)
    args = parser.parse_args()

    try:
        vpath = pathlib.Path(args.video)
        calib_data = json.loads(pathlib.Path(args.calib).read_text(encoding="utf-8"))
        court_meta = calibrate_court(calib_data["calib_points"], mode=calib_data.get("mode", "doubles"))
        H = np.array(court_meta["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
        wdir = pathlib.Path(args.weights_dir) if args.weights_dir else None

        shuttle_res = track_shuttle_in_video(vpath, calib_data, weights_dir=wdir)
        players_res = track_players_in_video(vpath, calib_data, weights_dir=wdir)
    except (FileNotFoundError, NotImplementedError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    shots, rallies = detect_shots_and_rallies(
        shuttle_res["frames"], players_res["frames"], H, fps=shuttle_res["fps"]
    )
    metrics = evaluate_shots(shots, calib_data.get("gt_shots", []))

    out_doc = {"video": args.video, "rallies": rallies, "shots": shots, "metrics": metrics}
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(f"Shots detected for {args.video}: P={metrics['precision']} R={metrics['recall']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
