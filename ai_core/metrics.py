from __future__ import annotations
import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
import yaml
from ai_core.players import track_players_in_video


def load_metrics_config() -> Dict[str, Any]:
    root = pathlib.Path(__file__).resolve().parent.parent
    cfg_path = root / "config" / "metrics.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _smooth_trajectory_with_gaps(
    pts: List[Optional[Tuple[float, float]]],
    fps: float,
    max_speed_mps: float = 8.5,
    excluded_frames: Optional[set[int]] = None,
) -> Tuple[List[Optional[Tuple[float, float]]], List[bool]]:
    """Reject isolated teleport outliers, mark >0.6s unobserved gaps, and smooth valid spans."""
    n = len(pts)
    if n == 0:
        return [], []
    obs = np.array([p is not None for p in pts], dtype=bool)
    xs = np.array([p[0] if p is not None else np.nan for p in pts], dtype=np.float64)
    ys = np.array([p[1] if p is not None else np.nan for p in pts], dtype=np.float64)
    if not np.any(obs):
        return [None] * n, [True] * n

    # 1. Reject isolated teleport spikes (>8.5 m/s in and >8.5 m/s out when bridging neighbors <= 6.8 m/s)
    for _pass in range(2):
        val_idx = np.where(obs)[0]
        if len(val_idx) < 3:
            break
        removed = False
        for k in range(1, len(val_idx) - 1):
            ip, ic, inx = int(val_idx[k - 1]), int(val_idx[k]), int(val_idx[k + 1])
            dt1 = max(1, ic - ip) / fps
            dt2 = max(1, inx - ic) / fps
            dt_b = max(1, inx - ip) / fps
            v1 = math.hypot(xs[ic] - xs[ip], ys[ic] - ys[ip]) / dt1
            v2 = math.hypot(xs[inx] - xs[ic], ys[inx] - ys[ic]) / dt2
            vb = math.hypot(xs[inx] - xs[ip], ys[inx] - ys[ip]) / dt_b
            if v1 > max_speed_mps and v2 > max_speed_mps and vb <= 6.8:
                obs[ic] = False
                xs[ic] = np.nan
                ys[ic] = np.nan
                removed = True
        if not removed:
            break

    if not np.any(obs):
        return [None] * n, [True] * n

    # Mark contiguous unobserved runs longer than 0.60s (>12 frames) so metrics never fabricate movement
    gap_thresh = max(12, int(round(fps * 0.60)))
    long_gap = [False] * n
    for i in excluded_frames or ():
        if 0 <= i < n:
            long_gap[i] = True
    i_run = 0
    while i_run < n:
        if not obs[i_run]:
            j_run = i_run
            while j_run < n and not obs[j_run]:
                j_run += 1
            if (j_run - i_run) > gap_thresh:
                for g_i in range(i_run, j_run):
                    long_gap[g_i] = True
            i_run = j_run
        else:
            i_run += 1

    # A discontinuity between two slow tracks can be an ID change. Break before
    # smoothing so the filter cannot turn the jump into a measured sprint.
    observed = np.flatnonzero(obs)
    def segment_speed(a: int, b: int) -> float:
        return math.hypot(xs[b] - xs[a], ys[b] - ys[a]) * fps / (b - a)

    for prev, left, right, following in zip(observed, observed[1:], observed[2:], observed[3:]):
        if long_gap[left + 1] or right - left > gap_thresh:
            continue
        if (segment_speed(left, right) > max_speed_mps
                and max(segment_speed(prev, left), segment_speed(right, following)) <= 6.8):
            long_gap[left + 1:right + 1] = [True] * (right - left)

    # Smooth each maximal segment separated by long unobserved gaps independently
    smoothed_out: List[Optional[Tuple[float, float]]] = [None] * n
    seg_start = 0
    while seg_start < n:
        if long_gap[seg_start]:
            seg_start += 1
            continue
        seg_end = seg_start
        while seg_end < n and not long_gap[seg_end]:
            seg_end += 1

        seg_len = seg_end - seg_start
        s_obs = obs[seg_start:seg_end]
        if np.any(s_obs):
            sx = xs[seg_start:seg_end].copy()
            sy = ys[seg_start:seg_end].copy()
            s_idx = np.arange(seg_len)
            for arr in (sx, sy):
                valid = ~np.isnan(arr)
                arr[~valid] = np.interp(s_idx[~valid], s_idx[valid], arr[valid])

            # Multi-frame ankle/bbox switching noise via median filter (~0.32s window)
            med_k = min(max(5, int(round(fps * 0.32)) | 1), seg_len if seg_len % 2 == 1 else max(1, seg_len - 1))
            if med_k >= 5:
                sx = median_filter(sx, size=med_k, mode="nearest")
                sy = median_filter(sy, size=med_k, mode="nearest")

            # Savitzky-Golay polynomial smoothing (~0.45s window)
            target_win = max(7, int(round(fps * 0.45)) | 1)
            win = min(target_win, seg_len if seg_len % 2 == 1 else seg_len - 1)
            if win >= 5:
                sx = savgol_filter(sx, window_length=win, polyorder=2, mode="interp")
                sy = savgol_filter(sy, window_length=win, polyorder=2, mode="interp")

            # Suppress in-place stance sway (< 0.28m net displacement over ~0.4s) without artificial 6.8 m/s ceiling
            w_half = max(3, int(round(fps * 0.20)))
            out_x = sx.copy()
            out_y = sy.copy()
            for k in range(1, seg_len):
                i0 = max(0, k - w_half)
                i1 = min(seg_len - 1, k + w_half)
                net_disp = math.hypot(sx[i1] - sx[i0], sy[i1] - sy[i0])
                if net_disp < 0.28:
                    out_x[k] = out_x[k - 1]
                    out_y[k] = out_y[k - 1]
                    continue
                dx = out_x[k] - out_x[k - 1]
                dy = out_y[k] - out_y[k - 1]
                step = math.hypot(dx, dy)
                if step < (0.30 / fps):
                    out_x[k] = out_x[k - 1]
                    out_y[k] = out_y[k - 1]


            for k in range(seg_len):
                smoothed_out[seg_start + k] = (round(float(out_x[k]), 4), round(float(out_y[k]), 4))
        seg_start = seg_end

    return smoothed_out, long_gap


def _smooth_trajectory(
    pts: List[Optional[Tuple[float, float]]],
    fps: float,
    max_speed_mps: float = 8.5,
) -> List[Optional[Tuple[float, float]]]:
    smoothed, _gaps = _smooth_trajectory_with_gaps(pts, fps=fps, max_speed_mps=max_speed_mps)
    return smoothed


def compute_player_metrics(
    raw_trajectories_m: Dict[str, List[Optional[Tuple[float, float]]]],
    fps: float = 30.0,
    shot_frames_by_player: Optional[Dict[str, List[int]]] = None,
    excluded_frames: Optional[set[int]] = None,
) -> Tuple[List[Dict[str, Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    cfg = load_metrics_config()
    net_y = float(cfg["court"]["net_y_m"])
    front_max = float(cfg["court"]["zones_from_net_m"]["front_max"])
    mid_max = float(cfg["court"]["zones_from_net_m"]["mid_max"])
    e_init = float(cfg["energy"]["initial"])
    e_min = float(cfg["energy"]["min"])
    dist_decay = float(cfg["energy"]["dist_decay_per_m"])
    shot_decay = float(cfg["energy"]["shot_decay"])
    cal_cfg = cfg["calories"]
    weight_kg = float(cal_cfg["body_weight_kg"])
    rest_k = float(cal_cfg["rest_kcal_per_kg_h"])
    move_k = float(cal_cfg["move_kcal_per_kg_km"])
    kcal_per_frame_rest = weight_kg * rest_k / (3600.0 * fps)

    total_frames = len(next(iter(raw_trajectories_m.values()))) if raw_trajectories_m else 0
    frames_out: List[Dict[str, Dict[str, Any]]] = [{} for _ in range(total_frames)]
    summary: Dict[str, Dict[str, Any]] = {}

    for pid, raw_pts in raw_trajectories_m.items():
        smoothed, long_gap = _smooth_trajectory_with_gaps(
            raw_pts, fps=fps, max_speed_mps=8.5, excluded_frames=excluded_frames
        )
        dist_cum = 0.0
        kcal = 0.0
        energy = e_init
        speeds: List[float] = []
        zones = {"front": 0, "mid": 0, "back": 0}
        valid_zone_frames = 0
        p_shots = set((shot_frames_by_player or {}).get(pid, []))
        w_spd_target = max(1, int(round(fps * 0.30)))

        for i, pt in enumerate(smoothed):
            if pt is None or (i < len(long_gap) and long_gap[i]):
                kcal += kcal_per_frame_rest
                frames_out[i][pid] = {
                    "foot_court_m": None,
                    "speed_mps": 0.0,
                    "dist_cum_m": round(dist_cum, 2),
                    "energy": energy,
                    "kcal_cum": None,
                }
                continue
            xm, ym = pt
            reentering_from_gap = i > 0 and (smoothed[i - 1] is None or long_gap[i - 1])
            if i > 0 and not reentering_from_gap and smoothed[i - 1] is not None:
                px_m, py_m = smoothed[i - 1]
                step_m = math.hypot(xm - px_m, ym - py_m)
            else:
                step_m = 0.0

            # Compute speed over sustained ~0.30s window staying strictly within observed span
            spd = 0.0
            if not reentering_from_gap and i > 0:
                back_steps = min(i, w_spd_target)
                actual_back = 0
                while actual_back < back_steps:
                    check_i = i - actual_back - 1
                    if smoothed[check_i] is None or long_gap[check_i]:
                        break
                    actual_back += 1
                if actual_back >= 1:
                    sx0, sy0 = smoothed[i - actual_back]
                    spd = round(math.hypot(xm - sx0, ym - sy0) * fps / actual_back, 2)

            dist_cum = round(dist_cum + step_m, 4)
            kcal += kcal_per_frame_rest + weight_kg * move_k * (step_m / 1000.0)
            s_pen = shot_decay if i in p_shots else 0.0
            energy = round(max(e_min, energy - step_m * dist_decay - s_pen), 2)
            speeds.append(spd)

            valid_zone_frames += 1
            d_net = abs(ym - net_y)
            if d_net <= front_max:
                zones["front"] += 1
            elif d_net <= mid_max:
                zones["mid"] += 1
            else:
                zones["back"] += 1

            frames_out[i][pid] = {
                "foot_court_m": [round(xm, 3), round(ym, 3)],
                "speed_mps": spd,
                "dist_cum_m": round(dist_cum, 2),
                "energy": energy,
                "kcal_cum": round(kcal, 3),
            }

        obs_denom = max(1, valid_zone_frames)
        summary[pid] = {
            "total_distance_m": round(dist_cum, 2),
            "avg_speed_mps": round(sum(speeds) / max(1, len(speeds)), 2),
            "max_speed_mps": round(max(speeds) if speeds else 0.0, 2),
            "kcal_total": round(kcal, 2),
            "zones_pct": {
                "front": round(100.0 * zones["front"] / obs_denom, 1),
                "mid": round(100.0 * zones["mid"] / obs_denom, 1),
                "back": round(100.0 * zones["back"] / obs_denom, 1),
            },
        }

    return frames_out, summary


def compute_uncalibrated_player_metrics(
    assigned_per_frame: List[Dict[str, Dict[str, Any]]],
    player_ids: List[str],
    fps: float = 30.0,
    shot_frames_by_player: Optional[Dict[str, List[int]]] = None,
    excluded_frames: Optional[set[int]] = None,
) -> Tuple[List[Dict[str, Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    """Compute honest calibration-free relative energy metrics (no fabricated meters or km/h)."""
    cfg = load_metrics_config()
    e_init = float(cfg["energy"]["initial"])
    e_min = float(cfg["energy"]["min"])
    shot_decay = float(cfg["energy"]["shot_decay"])
    total_frames = len(assigned_per_frame)
    frames_out: List[Dict[str, Dict[str, Any]]] = [{} for _ in range(total_frames)]
    summary: Dict[str, Dict[str, Any]] = {}
    excluded = excluded_frames or set()

    for pid in player_ids:
        energy = e_init
        prev_px: Optional[Tuple[float, float]] = None
        prev_frame_idx = -1
        p_shots = set((shot_frames_by_player or {}).get(pid, []))
        for i in range(total_frames):
            det = assigned_per_frame[i].get(pid)
            if i in excluded or not det or not det.get("foot_px"):
                frames_out[i][pid] = {
                    "foot_court_m": None,
                    "speed_mps": None,
                    "dist_cum_m": None,
                    "energy": round(energy, 2),
                    "kcal_cum": None,
                }
                if i in excluded:
                    prev_px = None
                continue
            cur_px = (float(det["foot_px"][0]), float(det["foot_px"][1]))
            bbox = det.get("bbox_px")
            bh = max(80.0, float(bbox[3] - bbox[1])) if (bbox and len(bbox) >= 4) else 160.0
            step_norm = 0.0
            if prev_px is not None and 0 < i - prev_frame_idx <= max(3, int(round(fps * 0.25))):
                step_px = math.hypot(cur_px[0] - prev_px[0], cur_px[1] - prev_px[1])
                if step_px <= bh * 0.8:
                    step_norm = min(0.4, step_px / bh)
            s_pen = shot_decay if i in p_shots else 0.0
            energy = round(max(e_min, energy - step_norm * 0.45 - s_pen), 2)
            prev_px = cur_px
            prev_frame_idx = i
            frames_out[i][pid] = {
                "foot_court_m": None,
                "speed_mps": None,
                "dist_cum_m": None,
                "energy": energy,
                "kcal_cum": None,
            }

        summary[pid] = {
            "total_distance_m": None,
            "avg_speed_mps": None,
            "max_speed_mps": None,
            "kcal_total": None,
            "zones_pct": None,
        }

    return frames_out, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute smoothed player trajectories and metrics.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--calib", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    calib_data = json.loads(pathlib.Path(args.calib).read_text(encoding="utf-8"))
    tracked = track_players_in_video(pathlib.Path(args.video), calib_data)

    raw_trajs: Dict[str, List[Optional[Tuple[float, float]]]] = {}
    if calib_data.get("initial_players"):
        for p in calib_data["initial_players"]:
            pid = p["id"]
            raw_trajs[pid] = [
                tuple(f.get("players", {}).get(pid, {}).get("foot_court_m"))
                if pid in f.get("players", {})
                else None
                for f in tracked["frames"]
            ]
    else:
        raw_trajs["p1"] = [
            tuple(f["detections"][0]["foot_court_m"]) if f["detections"] else None
            for f in tracked["frames"]
        ]

    frames_metrics, summary = compute_player_metrics(raw_trajs, fps=30.0)
    out_frames = [{"i": idx, "players": f_map} for idx, f_map in enumerate(frames_metrics)]
    out_doc = {"video": args.video, "frames": out_frames, "summary": summary}

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(f"Metrics computed for {args.video}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

