from __future__ import annotations
import argparse
import gc
import json
import pathlib
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
import cv2
import numpy as np
from scipy.signal import savgol_filter
from ai_core.court import adapt_calib_points_for_singles, auto_detect_court_points, calibrate_court
from ai_core.court_metric import (
    auto_detect_metric_homographies,
    mask_implausible_motion,
    validate_metric_homography,
)
from ai_core.metrics import compute_player_metrics, compute_uncalibrated_player_metrics
from ai_core.players import (
    assign_and_stitch_tracks,
    auto_init_players_from_detections,
    detect_match_mode_from_frames,
    detect_players_yolo_batch,
    filter_court_player_detections,
    filter_image_player_detections,
    is_closeup_cut_frame,
    recover_missing_players_from_neighbors,
    require_yolo_pose_model,
    select_best_seed_frame_dets,
)
from ai_core.multi_view import estimate_play_axis, suppress_static_spectators, validate_auto_homography
from ai_core.player_motion import (
    default_motion_model_path,
    default_multiview_motion_model_path,
    load_multiview_player_motion_model,
    load_player_motion_model,
)
from ai_core.shot_classifier import (
    default_model_path,
    default_multiview_model_path,
    default_v3_shot_model_path,
    load_multiview_shot_classifier,
    load_shot_classifier,
    load_v3_shot_classifier,
)
from ai_core.shots import detect_shots_and_rallies
from ai_core.shuttle import TRACKNET_H, TRACKNET_W, require_tracknet_weights, track_shuttle_in_video
from schema.models import MatchDocument


def _interpolate_assigned_tracks(
    kf_assigned: List[Dict[str, Dict[str, Any]]],
    kf_indices: List[int],
    total_frames: int,
    closeup_frames: frozenset[int] = frozenset(),
) -> List[Dict[str, Dict[str, Any]]]:
    """Linearly interpolate player poses, bboxes, and feet between adjacent keyframes."""
    out: List[Dict[str, Dict[str, Any]]] = [{} for _ in range(total_frames)]
    if not kf_assigned or not kf_indices:
        return out

    def _lerp(a: float, b: float, alpha: float) -> float:
        return a * (1.0 - alpha) + b * alpha

    for k_pos, f_idx in enumerate(kf_indices):
        if 0 <= f_idx < total_frames:
            out[f_idx] = {pid: dict(det) for pid, det in kf_assigned[k_pos].items()}

    for k_pos in range(len(kf_indices) - 1):
        k0 = kf_indices[k_pos]
        k1 = kf_indices[k_pos + 1]
        span = k1 - k0
        if span <= 1 or k0 in closeup_frames or k1 in closeup_frames:
            continue
        m0 = kf_assigned[k_pos]
        m1 = kf_assigned[k_pos + 1]
        for pid, d0 in m0.items():
            d1 = m1.get(pid)
            if d1 is None:
                continue
            cm0 = d0.get("foot_court_m")
            cm1 = d1.get("foot_court_m")
            fp0 = d0.get("foot_px")
            fp1 = d1.get("foot_px")
            can_interp = False
            if cm0 is not None and cm1 is not None:
                can_interp = ((cm1[0] - cm0[0]) ** 2 + (cm1[1] - cm0[1]) ** 2) ** 0.5 < 1.5
            elif fp0 is not None and fp1 is not None:
                b0 = d0.get("bbox_px")
                bh_ref = max(70.0, float(b0[3] - b0[1])) if (b0 and len(b0) >= 4) else 120.0
                can_interp = ((fp1[0] - fp0[0]) ** 2 + (fp1[1] - fp0[1]) ** 2) ** 0.5 < max(110.0, 0.95 * bh_ref)
            if not can_interp:
                continue
            pose0 = d0.get("pose_px")
            pose1 = d1.get("pose_px")
            for f_i in range(max(0, k0 + 1), min(total_frames, k1)):
                alpha = (f_i - k0) / span
                det_i: Dict[str, Any] = {
                    "raw_track_id": d0.get("raw_track_id", 0),
                    "foot_court_m": (
                        [round(_lerp(cm0[0], cm1[0], alpha), 3), round(_lerp(cm0[1], cm1[1], alpha), 3)]
                        if (cm0 is not None and cm1 is not None)
                        else None
                    ),
                    "conf": round(min(0.75, 0.85 * min(float(d0.get("conf", 0.8)), float(d1.get("conf", 0.8)))), 3),
                    "used_ankle": bool(d0.get("used_ankle") and d1.get("used_ankle")),
                }
                if fp0 and fp1:
                    det_i["foot_px"] = [
                        round(_lerp(fp0[0], fp1[0], alpha), 2),
                        round(_lerp(fp0[1], fp1[1], alpha), 2),
                    ]
                if d0.get("bbox_px") and d1.get("bbox_px"):
                    det_i["bbox_px"] = [round(_lerp(d0["bbox_px"][j], d1["bbox_px"][j], alpha), 1) for j in range(4)]
                if pose0 and pose1 and len(pose0) == 13 and len(pose1) == 13:
                    interp_pose: List[Optional[List[float]]] = []
                    for j_i in range(13):
                        p_a, p_b = pose0[j_i], pose1[j_i]
                        if p_a is not None and p_b is not None:
                            interp_pose.append([round(_lerp(p_a[0], p_b[0], alpha), 1), round(_lerp(p_a[1], p_b[1], alpha), 1)])
                        else:
                            interp_pose.append(None)
                    det_i["pose_px"] = interp_pose
                w0, w1 = d0.get("observed_wrists", {}), d1.get("observed_wrists", {})
                det_i["observed_wrists"] = {
                    joint: [round(_lerp(w0[joint][axis], w1[joint][axis], alpha), 2) for axis in (0, 1)]
                    for joint in w0 if joint in w1
                }
                sh0, sh1 = d0.get("shoulder_y_px"), d1.get("shoulder_y_px")
                if sh0 is not None and sh1 is not None:
                    det_i["shoulder_y_px"] = round(_lerp(float(sh0), float(sh1), alpha), 2)
                elif sh0 is not None:
                    det_i["shoulder_y_px"] = sh0
                out[f_i][pid] = det_i

    return out


def _smooth_series_px(arr: np.ndarray, target_win: int, blend: float = 1.0) -> np.ndarray:
    """Apply responsive Savitzky-Golay smoothing over a contiguous 1D pixel track."""
    n = len(arr)
    win = min(target_win, n if n % 2 == 1 else n - 1)
    if win < 5:
        return arr
    sm = savgol_filter(arr, window_length=win, polyorder=2, mode="interp")
    if blend < 1.0:
        return arr * (1.0 - blend) + sm * blend
    return sm


def _smooth_visual_tracks_px(
    assigned_per_frame: List[Dict[str, Dict[str, Any]]],
    player_ids: List[str],
    fps: float,
    closeup_frames: set[int],
) -> None:
    """Smooth foot_px, bbox_px, and 13-joint pose_px in place across contiguous segments."""
    total = len(assigned_per_frame)
    if total < 5:
        return
    base_win = 7 if fps > 35.0 else 5

    for pid in player_ids:
        seg: List[int] = []

        def _flush_seg(indices: List[int]) -> None:
            m = len(indices)
            if m < 5:
                return
            # 1) foot_px
            foot_idx = [k for k in indices if assigned_per_frame[k][pid].get("foot_px") is not None]
            if len(foot_idx) >= 5:
                fx = np.array([float(assigned_per_frame[k][pid]["foot_px"][0]) for k in foot_idx], dtype=np.float64)
                fy = np.array([float(assigned_per_frame[k][pid]["foot_px"][1]) for k in foot_idx], dtype=np.float64)
                s_fx = _smooth_series_px(fx, base_win)
                s_fy = _smooth_series_px(fy, base_win)
                for p_i, k in enumerate(foot_idx):
                    assigned_per_frame[k][pid]["foot_px"] = [round(float(s_fx[p_i]), 2), round(float(s_fy[p_i]), 2)]

            # 2) bbox_px
            box_idx = [k for k in indices if assigned_per_frame[k][pid].get("bbox_px") is not None]
            if len(box_idx) >= 5:
                bx = np.array([assigned_per_frame[k][pid]["bbox_px"] for k in box_idx], dtype=np.float64)
                for col in range(4):
                    bx[:, col] = _smooth_series_px(bx[:, col], base_win)
                for p_i, k in enumerate(box_idx):
                    assigned_per_frame[k][pid]["bbox_px"] = [round(float(bx[p_i, c]), 1) for c in range(4)]

            # 3) 13-joint pose_px (lighter blend on wrists 5,6 to preserve crisp racket swings)
            for j_i in range(13):
                j_runs: List[List[int]] = []
                cur: List[int] = []
                for k in indices:
                    pose = assigned_per_frame[k][pid].get("pose_px")
                    if pose and len(pose) == 13 and pose[j_i] is not None:
                        cur.append(k)
                    else:
                        if len(cur) >= 5:
                            j_runs.append(cur)
                        cur = []
                if len(cur) >= 5:
                    j_runs.append(cur)
                blend = 0.55 if j_i in (5, 6) else 0.90
                for run in j_runs:
                    jx = np.array([float(assigned_per_frame[k][pid]["pose_px"][j_i][0]) for k in run], dtype=np.float64)
                    jy = np.array([float(assigned_per_frame[k][pid]["pose_px"][j_i][1]) for k in run], dtype=np.float64)
                    s_jx = _smooth_series_px(jx, base_win, blend=blend)
                    s_jy = _smooth_series_px(jy, base_win, blend=blend)
                    for p_i, k in enumerate(run):
                        assigned_per_frame[k][pid]["pose_px"][j_i] = [round(float(s_jx[p_i]), 1), round(float(s_jy[p_i]), 1)]

        for i in range(total):
            if i in closeup_frames or pid not in assigned_per_frame[i]:
                if len(seg) >= 5:
                    _flush_seg(seg)
                seg = []
            else:
                seg.append(i)
        if len(seg) >= 5:
            _flush_seg(seg)


def run_pipeline(
    video_path: pathlib.Path,
    calib_data: Dict[str, Any],
    match_id: str = "match_001",
    player_stride: int = 0,
    max_frames: int = 900,
    progress_cb: Optional[Callable[[int], None]] = None,
    player_detector_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
    shuttle_detector_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    weights_dir: Optional[pathlib.Path] = None,
    start_frame: int = 0,
    timings_out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t_pipeline_start = time.perf_counter()

    def report_progress(pct: int, msg: Optional[str] = None) -> None:
        if progress_cb is not None:
            try:
                progress_cb(pct)
            except Exception:
                pass
        if msg:
            print(f"STATUS:{msg}", flush=True)

    report_progress(10, "Đang chuẩn bị phân tích...")
    t_court_start = time.perf_counter()
    req_mode = calib_data.get("mode", "auto")
    if req_mode not in ("singles", "doubles", "auto"):
        req_mode = "auto"
    raw_calib_pts = calib_data.get("calib_points") or []
    calibrated = False
    court_meta: Optional[Dict[str, Any]] = None
    H: Optional[np.ndarray] = None
    H_inv: Optional[np.ndarray] = None
    dims_m: Optional[Dict[str, float]] = None
    auto_best_frame_bgr: Optional[np.ndarray] = None
    resolved_mode = "singles" if req_mode == "singles" else "doubles"

    if len(raw_calib_pts) >= 4:
        court_meta = calibrate_court(raw_calib_pts, mode=resolved_mode)
        H = np.array(court_meta["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
        H_inv = np.linalg.inv(H)
        dims_m = court_meta["dims_m"]
        calibrated = True
    else:
        # Option 2: Silent background auto-scale. Never block or fail if lines aren't clear.
        try:
            cached_court_frames: Dict[int, np.ndarray] = {}
            auto_c = auto_detect_court_points(
                video_path, mode="doubles", max_frames=max_frames, frame_cache=cached_court_frames
            )
            if (
                not auto_c.get("fallback_manual")
                and len(auto_c.get("calib_points") or []) >= 6
                and float(auto_c.get("detection_score", 0.0)) >= 0.52
            ):
                best_f_c = int(auto_c.get("best_frame_idx", 0))
                auto_best_frame_bgr = cached_court_frames.get(best_f_c)
                pts_use = auto_c["calib_points"]
                cal_mode = "singles" if req_mode == "singles" else "doubles"
                if cal_mode == "singles":
                    pts_use = adapt_calib_points_for_singles(pts_use, frame_bgr=auto_best_frame_bgr)
                cand_meta = calibrate_court(pts_use, mode=cal_mode)
                if float(cand_meta.get("reproj_error_m", 999.0)) <= 0.30:
                    court_meta = cand_meta
                    H = np.array(court_meta["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
                    H_inv = np.linalg.inv(H)
                    dims_m = court_meta["dims_m"]
                    calibrated = True
        except Exception:
            calibrated = False
            court_meta = None
            H = None
            H_inv = None
            dims_m = None

    court_auto_sec = time.perf_counter() - t_court_start
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    est_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if vw <= 0 or vh <= 0:
        cap.release()
        raise ValueError("Invalid video dimensions")
    safe_start = max(0, int(start_frame or 0))
    if est_total > 0 and safe_start >= est_total:
        safe_start = max(0, est_total - 1)
    limit_frames = max_frames if (max_frames is not None and max_frames > 0) else float("inf")
    initial_players = calib_data.get("initial_players") or []
    anchor_frame = calib_data.get("anchor_frame_idx") if initial_players else None
    anchor_offset = None
    if anchor_frame is not None:
        if (type(anchor_frame) is not int or not safe_start <= anchor_frame < safe_start + limit_frames
                or (est_total > 0 and anchor_frame >= est_total)):
            cap.release()
            raise ValueError("Khung gán VĐV nằm ngoài đoạn phân tích. Hãy dò lại trong đoạn hoặc chọn đoạn dài hơn.")
        anchor_offset = anchor_frame - safe_start
    try:
        yolo_model = None if player_detector_fn is not None else require_yolo_pose_model(weights_dir)
        if shuttle_detector_fn is None:
            require_tracknet_weights(weights_dir)
    except Exception:
        cap.release()
        raise
    if safe_start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, safe_start)

    if player_stride <= 0:
        if player_detector_fn is None:
            import torch
            eff_stride = (2 if fps >= 45.0 else 1) if torch.cuda.is_available() else (4 if fps >= 45.0 else 3)
        else:
            eff_stride = 1
    else:
        eff_stride = max(1, player_stride)
    avail_frames = max(1, est_total - safe_start) if est_total > 0 else 300
    target_total = min(int(limit_frames), avail_frames) if limit_frames != float("inf") else avail_frames
    target_total = max(1, target_total)
    keyframe_raw_unfiltered: List[List[Dict[str, Any]]] = []
    keyframe_raw: List[List[Dict[str, Any]]] = []
    keyframe_indices: List[int] = []
    closeup_keyframes: set[int] = set()
    precomputed_bg_samples: List[Tuple[int, np.ndarray]] = []
    bg_target_count = 28
    bg_sample_stride = max(1, target_total // bg_target_count)
    idx = 0
    t_yolo_start = time.perf_counter()

    if player_detector_fn is not None:
        while idx < limit_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % eff_stride == 0 or idx == anchor_offset or idx == target_total - 1:
                dets = player_detector_fn(frame)
                if is_closeup_cut_frame(dets, vh, vw):
                    closeup_keyframes.add(idx)
                keyframe_raw_unfiltered.append(dets)
                filt = filter_court_player_detections(
                    dets, H, dims_m, vh, vw, mode=resolved_mode
                )
                keyframe_raw.append(filt)
                keyframe_indices.append(idx)
            idx += 1
            if idx % 15 == 0 or idx == target_total or idx == limit_frames:
                pct = min(55, 10 + int(45 * idx / target_total))
                report_progress(pct, f"Đang nhận diện người chơi: khung {idx}/{target_total} ({pct}%)")
    else:
        import torch

        batch_size = 16 if torch.cuda.is_available() else 4
        pending_entries: List[Tuple[np.ndarray, int]] = []

        def _flush_yolo_batch() -> None:
            if not pending_entries:
                return
            batch_dets = detect_players_yolo_batch([entry[0] for entry in pending_entries], yolo_model)
            for (fr_bgr, f_idx_kf), raw_dets in zip(pending_entries, batch_dets):
                is_cu = is_closeup_cut_frame(raw_dets, vh, vw)
                if is_cu:
                    closeup_keyframes.add(f_idx_kf)
                elif (
                    shuttle_detector_fn is None
                    and len(precomputed_bg_samples) < bg_target_count + 4
                    and (f_idx_kf % bg_sample_stride < eff_stride)
                    and (not precomputed_bg_samples or f_idx_kf - precomputed_bg_samples[-1][0] >= max(1, bg_sample_stride - eff_stride))
                ):
                    rgb_s = cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB)
                    precomputed_bg_samples.append(
                        (f_idx_kf, cv2.resize(rgb_s, (TRACKNET_W, TRACKNET_H), interpolation=cv2.INTER_AREA))
                    )
                keyframe_raw_unfiltered.append(raw_dets)
                filt = filter_court_player_detections(
                    raw_dets, H, dims_m, vh, vw, mode=resolved_mode
                )
                keyframe_raw.append([dict(item) for item in filt])
                keyframe_indices.append(f_idx_kf)
            pending_entries.clear()
            if len(keyframe_raw) % 200 == 0:
                gc.collect()
            pct = min(55, 10 + int(45 * idx / target_total))
            report_progress(pct, f"Đang nhận diện người chơi: khung {idx}/{target_total} ({pct}%)")

        while idx < limit_frames:
            if idx % eff_stride == 0 or idx == anchor_offset or idx == target_total - 1:
                ok, frame = cap.read()
                if not ok:
                    break
                pending_entries.append((frame, idx))
            else:
                ok = cap.grab()
                if not ok:
                    break
            idx += 1
            if len(pending_entries) >= batch_size:
                _flush_yolo_batch()

        _flush_yolo_batch()
    cap.release()
    yolo_pose_sec = time.perf_counter() - t_yolo_start

    total_frames = idx
    if total_frames == 0:
        raise ValueError("Video contains 0 readable frames")

    t_stitch_start = time.perf_counter()
    if keyframe_raw_unfiltered and player_detector_fn is None:
        keyframe_raw_unfiltered = suppress_static_spectators(keyframe_raw_unfiltered, vw, vh)
    play_axis = estimate_play_axis(keyframe_raw_unfiltered, vw, vh) if keyframe_raw_unfiltered else None

    # Validate auto-detected rear-view homography against observed player cloud (reject on side-view!)
    if (
        calibrated
        and len(raw_calib_pts) < 4
        and play_axis is not None
        and keyframe_raw_unfiltered
        and not validate_auto_homography(H, dims_m, keyframe_raw_unfiltered, play_axis, vw, vh, mode=resolved_mode)
    ):
        calibrated = False
        court_meta = None
        H = None
        H_inv = None
        dims_m = None

    # Real meters & court-based player filtering on ANY camera angle: solve orientation-agnostic
    # court homography BEFORE mode detection and stitching. Kept separate from rear-view `court.calibrated`
    # so Sân 2D stays gated while meters, player count, and V3 shot classification use full geometry.
    metric_H: Optional[np.ndarray] = None
    metric_info: Optional[Dict[str, Any]] = None
    t_metric_start = time.perf_counter()
    if not calibrated and player_detector_fn is None and keyframe_raw_unfiltered:
        try:
            px_val_dets = [
                [
                    {
                        "foot_px": [
                            (float(d["bbox_px"][0]) + float(d["bbox_px"][2])) * 0.5,
                            float(d["bbox_px"][3]),
                        ],
                        "bbox_px": d["bbox_px"],
                    }
                    for d in raw_d
                    if d.get("bbox_px") and len(d["bbox_px"]) >= 4
                ]
                for raw_d in keyframe_raw_unfiltered
            ]
            for metric_res in auto_detect_metric_homographies(video_path, start_frame=safe_start, total_frames=total_frames):
                metric_H_cand = np.array(metric_res["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
                metric_chk = validate_metric_homography(metric_H_cand, px_val_dets, mode=resolved_mode)
                if metric_chk["ok"]:
                    metric_H = metric_H_cand
                    metric_info = {**{k: v for k, v in metric_res.items() if k != "homography_img_to_court"}, **metric_chk}
                    break
        except Exception:
            metric_H = None
            metric_info = None
    metric_court_sec = time.perf_counter() - t_metric_start

    active_H: Optional[np.ndarray] = H if (calibrated and H is not None) else metric_H
    active_dims: Optional[Dict[str, float]] = (
        dims_m
        if (calibrated and dims_m is not None)
        else ({"width": 6.1, "length": 13.4, "net_y": 6.7} if metric_H is not None else None)
    )

    if req_mode == "auto" and keyframe_raw_unfiltered:
        sample_step_m = max(1, len(keyframe_raw_unfiltered) // 12)
        mode_res = detect_match_mode_from_frames(
            keyframe_raw_unfiltered[::sample_step_m], active_H, active_dims, vh, vw, play_axis=play_axis
        )
        if mode_res.get("frames_evaluated", 0) > 0:
            resolved_mode = mode_res["mode"]
            if resolved_mode == "singles" and calibrated and court_meta and court_meta.get("mode") == "doubles":
                try:
                    pts_s = adapt_calib_points_for_singles(court_meta["calib_points"], frame_bgr=auto_best_frame_bgr)
                    cand_s = calibrate_court(pts_s, mode="singles")
                    if float(cand_s.get("reproj_error_m", 999.0)) <= 0.30 and (
                        play_axis is None
                        or len(raw_calib_pts) >= 4
                        or validate_auto_homography(
                            np.array(cand_s["homography_img_to_court"], dtype=np.float64).reshape(3, 3),
                            cand_s["dims_m"], keyframe_raw_unfiltered, play_axis, vw, vh, mode="singles"
                        )
                    ):
                        court_meta = cand_s
                        H = np.array(court_meta["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
                        H_inv = np.linalg.inv(H)
                        dims_m = court_meta["dims_m"]
                        active_H = H
                        active_dims = dims_m
                except Exception:
                    pass
    if keyframe_raw_unfiltered and (not calibrated or req_mode == "auto"):
        keyframe_raw = [
            [
                dict(item)
                for item in (
                    filter_court_player_detections(raw_d, active_H, active_dims, vh, vw, mode=resolved_mode)
                    if (active_H is not None and active_dims is not None)
                    else filter_image_player_detections(raw_d, vh, vw, mode=resolved_mode, play_axis=play_axis)
                )
            ]
            for raw_d in keyframe_raw_unfiltered
        ]

    # Only extend close-up detection between two consecutive samples with evidence.
    closeup_frames = set(closeup_keyframes)
    for left, right in zip(keyframe_indices, keyframe_indices[1:]):
        if left in closeup_keyframes and right in closeup_keyframes:
            closeup_frames.update(range(left + 1, right))

    anchor_index = None
    if anchor_offset is not None:
        if anchor_offset >= total_frames:
            raise ValueError("Khung gán VĐV nằm ngoài đoạn phân tích. Hãy chọn đoạn dài hơn hoặc gán lại VĐV.")
        anchor_index = keyframe_indices.index(anchor_offset)
    if not initial_players and keyframe_raw:
        seed_dets = select_best_seed_frame_dets(keyframe_raw, mode=resolved_mode, dims_m=active_dims, play_axis=play_axis)
        anchor_index = next(i for i, dets in enumerate(keyframe_raw) if dets is seed_dets)
        lo_n = max(0, anchor_index - 15)
        hi_n = min(len(keyframe_raw), anchor_index + 16)
        merged_seed = recover_missing_players_from_neighbors(
            seed_dets, keyframe_raw[lo_n:hi_n], mode=resolved_mode, dims_m=active_dims, play_axis=play_axis
        )
        initial_players = auto_init_players_from_detections(
            merged_seed, mode=resolved_mode, dims_m=active_dims, fill_missing=False, play_axis=play_axis
        )

    report_progress(56, f"Đang ghép nối vị trí người chơi ({total_frames} khung)...")
    motion_model = None
    mv_motion_model = None
    if player_detector_fn is None:
        motion_model = load_player_motion_model(weights_dir=weights_dir)
        mv_motion_model = load_multiview_player_motion_model(default_multiview_motion_model_path(weights_dir))
    if initial_players:
        kf_assigned, _switches = assign_and_stitch_tracks(
            keyframe_raw, initial_players, active_H, stride_frames=eff_stride, anchor_index=anchor_index,
            motion_model=motion_model, play_axis=play_axis, mv_motion_model=mv_motion_model,
        )
        assigned_per_frame = _interpolate_assigned_tracks(
            kf_assigned, keyframe_indices, total_frames, frozenset(closeup_frames)
        )
        _smooth_visual_tracks_px(
            assigned_per_frame, [p["id"] for p in initial_players], fps=fps, closeup_frames=closeup_frames
        )
    else:
        assigned_per_frame = [{} for _ in range(total_frames)]

    stitch_smooth_sec = time.perf_counter() - t_stitch_start
    t_tracknet_start = time.perf_counter()

    def shuttle_prog(done: int, tot: int) -> None:
        pct = min(94, 56 + int(38 * done / max(1, tot)))
        report_progress(pct, f"Đang theo dõi đường cầu: khung {done}/{tot} ({pct}%)")

    shuttle_res = track_shuttle_in_video(
        video_path,
        calib_data,
        detector_fn=shuttle_detector_fn,
        weights_dir=weights_dir,
        max_frames=total_frames,
        progress_cb=shuttle_prog if progress_cb is not None else None,
        start_frame=safe_start,
        excluded_frames=closeup_frames,
        precomputed_bg_samples=precomputed_bg_samples if len(precomputed_bg_samples) >= 8 else None,
    )
    shuttle_frames = shuttle_res["frames"][:total_frames]
    tracknet_sec = time.perf_counter() - t_tracknet_start
    t_shots_start = time.perf_counter()
    player_frames_wrapped = [{"i": i, "players": assigned_per_frame[i]} for i in range(total_frames)]
    shot_clf = None
    mv_shot_clf = None
    v3_shot_clf = None
    if shuttle_detector_fn is None:
        v3_shot_clf = load_v3_shot_classifier(default_v3_shot_model_path(weights_dir))
        if v3_shot_clf is None:
            shot_clf = load_shot_classifier(default_model_path(weights_dir))
            mv_shot_clf = load_multiview_shot_classifier(default_multiview_model_path(weights_dir))
        active_name = (
            v3_shot_clf.get("model_name", "V3")
            if v3_shot_clf is not None
            else (
                mv_shot_clf.get("model_name", "MultiView_v2")
                if (active_H is None and mv_shot_clf is not None)
                else (shot_clf.get("model_name", "model") if shot_clf is not None else "quy tắc hình học Tầng 1")
            )
        )
        report_progress(95, f"Đang tổng hợp các pha cầu ({active_name})...")
    else:
        report_progress(95, "Đang tổng hợp các pha cầu...")
    shots, rallies = detect_shots_and_rallies(
        shuttle_frames,
        player_frames_wrapped,
        active_H,
        fps=fps,
        frame_h=vh,
        player_teams={p["id"]: p["team"] for p in initial_players},
        shot_classifier=shot_clf,
        court_width_m=float(active_dims["width"]) if active_dims else 6.1,
        court_length_m=float(active_dims["length"]) if active_dims else 13.4,
        play_axis=play_axis,
        multiview_classifier=mv_shot_clf,
        v3_classifier=v3_shot_clf,
    )

    shot_frames_by_player: Dict[str, List[int]] = {}
    for s in shots:
        shot_frames_by_player.setdefault(s["player_id"], []).append(s["frame"])

    if calibrated and H_inv is not None:
        raw_trajs: Dict[str, List[Optional[Tuple[float, float]]]] = {}
        for p in initial_players:
            pid = p["id"]
            raw_trajs[pid] = [
                tuple(assigned_per_frame[i][pid]["foot_court_m"])
                if (pid in assigned_per_frame[i] and assigned_per_frame[i][pid].get("foot_court_m") is not None)
                else None
                for i in range(total_frames)
            ]
        frames_metrics, summary = compute_player_metrics(
            raw_trajs, fps=fps, shot_frames_by_player=shot_frames_by_player, excluded_frames=closeup_frames
        )
    elif metric_H is not None:
        def _foot_to_m(det: Optional[Dict[str, Any]]) -> Optional[Tuple[float, float]]:
            fp = det.get("foot_px") if det else None
            if not fp:
                return None
            v = metric_H @ np.array([float(fp[0]), float(fp[1]), 1.0], dtype=np.float64)
            if abs(float(v[2])) < 1e-9:
                return None
            return float(v[0] / v[2]), float(v[1] / v[2])

        metric_trajs: Dict[str, List[Optional[Tuple[float, float]]]] = {
            p["id"]: [_foot_to_m(assigned_per_frame[i].get(p["id"])) for i in range(total_frames)]
            for p in initial_players
        }
        from ai_core.metrics import load_metrics_config

        mc_cfg = load_metrics_config().get("metric_court", {})
        dropped_total = 0
        for pid_m in list(metric_trajs):
            metric_trajs[pid_m], dropped = mask_implausible_motion(
                metric_trajs[pid_m],
                fps,
                float(mc_cfg.get("max_plausible_speed_mps", 9.0)),
                float(mc_cfg.get("speed_window_sec", 0.20)),
            )
            dropped_total += dropped
        if metric_info is not None:
            metric_info["unmeasured_frames"] = dropped_total
        frames_metrics, summary = compute_player_metrics(
            metric_trajs, fps=fps, shot_frames_by_player=shot_frames_by_player, excluded_frames=closeup_frames
        )
    else:
        frames_metrics, summary = compute_uncalibrated_player_metrics(
            assigned_per_frame,
            [p["id"] for p in initial_players],
            fps=fps,
            shot_frames_by_player=shot_frames_by_player,
            excluded_frames=closeup_frames,
        )

    def c2p(xm: float, ym: float) -> Tuple[float, float]:
        assert H_inv is not None
        v = H_inv @ np.array([xm, ym, 1.0], dtype=np.float64)
        w = float(v[2]) if abs(float(v[2])) > 1e-9 else 1e-9
        return round(float(v[0] / w), 1), round(float(v[1] / w), 1)

    frames_doc: List[Dict[str, Any]] = []
    for i in range(total_frames):
        sf = shuttle_frames[i] if i < len(shuttle_frames) else {"x_px": None, "y_px": None, "visible": False, "conf": 0.0}
        p_out: Dict[str, Any] = {}
        for p in initial_players:
            pid = p["id"]
            pm = frames_metrics[i].get(pid, {})
            raw_det = assigned_per_frame[i].get(pid)
            if raw_det and (raw_det.get("foot_court_m") is not None or raw_det.get("foot_px") is not None):
                cm_val = pm.get("foot_court_m") if (calibrated or metric_H is not None) else None
                xm, ym = (cm_val[0], cm_val[1]) if cm_val is not None else (None, None)
                fp_val = raw_det.get("foot_px")
                fx, fy = (fp_val[0], fp_val[1]) if fp_val is not None else (None, None)
                bbox = raw_det.get("bbox_px")
                conf = raw_det.get("conf", 0.0)
                pose_px = raw_det.get("pose_px")
            elif calibrated and H_inv is not None and pm.get("foot_court_m") is not None:
                xm, ym = pm["foot_court_m"]
                fx, fy = c2p(xm, ym)
                bbox = None
                conf = 0.5
                pose_px = None
            else:
                xm, ym = None, None
                fx, fy = None, None
                bbox = None
                conf = 0.0
                pose_px = None

            p_out[pid] = {
                "bbox_px": bbox,
                "foot_px": [fx, fy] if fx is not None and fy is not None else None,
                "foot_court_m": [xm, ym] if xm is not None and ym is not None else None,
                "speed_mps": pm.get("speed_mps"),
                "dist_cum_m": pm.get("dist_cum_m"),
                "energy": pm.get("energy", 100.0),
                "kcal_cum": pm.get("kcal_cum"),
                "conf": conf,
                "foot_from_pose": bool(raw_det.get("used_ankle")) if raw_det else False,
                "pose_px": pose_px,
            }
        frames_doc.append(
            {
                "i": i,
                "t": round((safe_start + i) / fps, 4),
                "court_visible": i not in closeup_frames,
                "shuttle": {
                    "x_px": sf["x_px"],
                    "y_px": sf["y_px"],
                    "visible": sf["visible"],
                    "conf": sf["conf"],
                    "interpolated": bool(sf.get("interpolated")),
                },
                "players": p_out,
            }
        )

    distinct_palette = ["#38BDF8", "#F97316", "#F43F5E", "#A78BFA"]
    players_meta = []
    for p_idx, p in enumerate(initial_players):
        # Ensure each player has a unique readable color even if caller supplied duplicate team colors
        chosen_col = p.get("color")
        if not chosen_col or any(prev["color"] == chosen_col for prev in players_meta):
            chosen_col = distinct_palette[p_idx % len(distinct_palette)]
        players_meta.append({"id": p["id"], "name": p["name"], "team": p["team"], "color": chosen_col})

    if calibrated and court_meta is not None:
        court_doc = {
            "mode": court_meta["mode"],
            "calibrated": True,
            "dims_m": court_meta["dims_m"],
            "calib_points": court_meta["calib_points"],
            "homography_img_to_court": court_meta["homography_img_to_court"],
            "reproj_error_m": court_meta["reproj_error_m"],
        }
    else:
        w_default = 5.18 if resolved_mode == "singles" else 6.1
        court_doc = {
            "mode": resolved_mode,
            "calibrated": False,
            "dims_m": {"width": w_default, "length": 13.4, "net_y": 6.7},
            "calib_points": [],
            "homography_img_to_court": None,
            "reproj_error_m": None,
        }

    doc_dict = {
        "schema_version": "2.0",
        "match_id": match_id,
        "video": {
            "fps": fps,
            "total_frames": total_frames,
            "duration_sec": round(total_frames / fps, 3),
            "width": vw,
            "height": vh,
            "start_frame": safe_start,
        },
        "court": court_doc,
        "players": players_meta,
        "rallies": rallies,
        "shots": shots,
        "frames": frames_doc,
        "summary": summary,
    }
    MatchDocument.model_validate(doc_dict)
    shots_metrics_sec = time.perf_counter() - t_shots_start
    total_pipeline_sec = time.perf_counter() - t_pipeline_start
    if timings_out is not None:
        device_name = "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                device_name = "cuda"
        except Exception:
            pass
        dur_val = round(total_frames / fps, 3)
        timings_out.update(
            {
                "court_auto_sec": round(court_auto_sec, 3),
                "yolo_pose_sec": round(yolo_pose_sec, 3),
                "stitch_smooth_sec": round(stitch_smooth_sec, 3),
                "tracknet_sec": round(tracknet_sec, 3),
                "shots_metrics_sec": round(shots_metrics_sec, 3),
                "total_pipeline_sec": round(total_pipeline_sec, 3),
                "fps": round(fps, 3),
                "width": vw,
                "height": vh,
                "total_frames": total_frames,
                "duration_sec": dur_val,
                "calibrated": calibrated,
                "metric_court_sec": round(metric_court_sec, 3),
                "metric_homography": metric_info,
                "mode": resolved_mode,
                "player_stride_effective": eff_stride,
                "shots_count": len(shots),
                "rallies_count": len(rallies),
                "device": device_name,
                "realtime_ratio": round(total_pipeline_sec / max(0.001, dur_val), 2),
            }
        )
    report_progress(100, f"Hoàn tất phân tích ({total_frames} khung hình, {len(shots)} cú đánh)")
    return doc_dict


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full AI badminton pipeline to produce match.json.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--calib", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--player-stride", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=900)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--benchmark-out", default=None)
    args = parser.parse_args()

    timings: Dict[str, Any] = {}
    try:
        calib_data = json.loads(pathlib.Path(args.calib).read_text(encoding="utf-8"))
        wdir = pathlib.Path(args.weights_dir) if args.weights_dir else None
        doc = run_pipeline(
            pathlib.Path(args.video),
            calib_data,
            player_stride=args.player_stride,
            max_frames=args.max_frames,
            progress_cb=lambda pct: print(f"PROGRESS:{pct}", flush=True),
            weights_dir=wdir,
            start_frame=args.start_frame,
            timings_out=timings if args.benchmark_out else None,
        )
    except (FileNotFoundError, NotImplementedError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_json = time.perf_counter()
    if doc["video"]["total_frames"] > 500:
        out_text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
    else:
        out_text = json.dumps(doc, indent=2, ensure_ascii=False)
    out_path.write_text(out_text + "\n", encoding="utf-8")
    if args.benchmark_out:
        timings["json_serialize_sec"] = round(time.perf_counter() - t_json, 3)
        bench_path = pathlib.Path(args.benchmark_out)
        bench_path.parent.mkdir(parents=True, exist_ok=True)
        bench_path.write_text(json.dumps(timings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Pipeline complete -> {out_path} ({doc['video']['total_frames']} frames, {len(doc['shots'])} shots)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
