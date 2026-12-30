from __future__ import annotations
import pathlib
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from ai_core.players import (
    auto_init_players_from_detections,
    detect_match_mode_from_frames,
    detect_players_yolo_batch,
    filter_court_player_detections,
    filter_image_player_detections,
    recover_missing_players_from_neighbors,
    require_yolo_pose_model,
    select_best_seed_frame_dets,
)


def probe_video_auto_setup(
    video_path: pathlib.Path,
    mode: str = "auto",
    custom_frame: Optional[int] = None,
    max_frames: int = 0,
    weights_dir: Optional[pathlib.Path] = None,
    detector_batch_fn: Any = None,
    codec: str = "h264",
    transcoded: bool = False,
) -> Dict[str, Any]:
    """Probe video metadata and auto-detect match mode + initial player positions."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Video tải lên không đọc được khung hình hợp lệ")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if vw <= 0 or vh <= 0:
        cap.release()
        raise ValueError("Video tải lên không đọc được khung hình hợp lệ")

    scope = min(n, max_frames) if n > 0 and max_frames > 0 else max(n, max_frames)
    cand_indices: List[int] = []
    if custom_frame is not None and custom_frame >= 0 and (scope <= 0 or custom_frame < scope):
        cand_indices.append(int(custom_frame))
    if scope > 1:
        cand_indices.extend(round((scope - 1) * frac) for frac in (0.14, 0.28, 0.44, 0.60, 0.76, 0.88))
    else:
        cand_indices.append(0)
    cand_indices = list(dict.fromkeys(cand_indices))[:6]

    sampled_frames: List[np.ndarray] = []
    sampled_indices: List[int] = []
    for f_idx in cand_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok_f, fr = cap.read()
        if not ok_f or fr is None:
            continue
        if float(np.mean(fr[::8, ::8])) < 14.0:
            continue
        sampled_frames.append(fr)
        sampled_indices.append(f_idx)
    if not sampled_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok_f, fr = cap.read()
        if ok_f and fr is not None:
            sampled_frames.append(fr)
            sampled_indices.append(0)
    cap.release()
    if not sampled_frames:
        raise ValueError("Video tải lên không đọc được khung hình hợp lệ")

    if detector_batch_fn is not None:
        raw_dets_list = detector_batch_fn(sampled_frames)
    else:
        ym = require_yolo_pose_model(weights_dir)
        raw_dets_list = detect_players_yolo_batch(sampled_frames, ym)

    from ai_core.multi_view import estimate_play_axis, suppress_static_spectators

    raw_dets_list = suppress_static_spectators(raw_dets_list, vw, vh)
    play_axis = estimate_play_axis(raw_dets_list, vw, vh) if raw_dets_list else None

    setup_H: Optional[np.ndarray] = None
    setup_dims: Optional[Dict[str, float]] = None
    if detector_batch_fn is None and raw_dets_list:
        try:
            from ai_core.court import auto_detect_court_points, calibrate_court
            from ai_core.court_metric import auto_detect_metric_homographies, validate_metric_homography
            from ai_core.multi_view import validate_auto_homography

            px_dets_for_val = [
                [
                    {
                        "foot_px": [
                            (float(d["bbox_px"][0]) + float(d["bbox_px"][2])) * 0.5,
                            float(d["bbox_px"][3]),
                        ],
                        "bbox_px": d["bbox_px"],
                    }
                    for d in fd
                    if d.get("bbox_px") and len(d["bbox_px"]) >= 4
                ]
                for fd in raw_dets_list
            ]
            for m_res in auto_detect_metric_homographies(
                video_path,
                start_frame=0,
                total_frames=scope,
                fractions=(0.20, 0.50, 0.80),
                top_k=6,
            ):
                H_cand = np.array(m_res["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
                chk = validate_metric_homography(H_cand, px_dets_for_val, mode="doubles")
                if chk["ok"]:
                    setup_H = H_cand
                    setup_dims = {"width": 6.1, "length": 13.4, "net_y": 6.7}
                    break
            if setup_H is None:
                auto_c = auto_detect_court_points(
                    video_path, mode="doubles", max_frames=min(scope, 450) if scope > 0 else 450
                )
                if (
                    not auto_c.get("fallback_manual")
                    and len(auto_c.get("calib_points") or []) >= 6
                    and float(auto_c.get("detection_score", 0.0)) >= 0.52
                ):
                    c_meta = calibrate_court(auto_c["calib_points"], mode="doubles")
                    H_cand = np.array(c_meta["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
                    dims_cand = c_meta["dims_m"]
                    if float(c_meta.get("reproj_error_m", 999.0)) <= 0.30 and (
                        play_axis is None
                        or validate_auto_homography(H_cand, dims_cand, raw_dets_list, play_axis, vw, vh, mode="doubles")
                    ):
                        setup_H = H_cand
                        setup_dims = dims_cand
        except Exception:
            setup_H = None
            setup_dims = None

    req_mode = mode if mode in ("singles", "doubles", "auto") else "auto"
    mode_info = None
    if req_mode == "auto" and raw_dets_list:
        mode_info = detect_match_mode_from_frames(raw_dets_list, setup_H, setup_dims, vh, vw, play_axis=play_axis)
        resolved_mode = mode_info["mode"]
    else:
        resolved_mode = "singles" if req_mode == "singles" else "doubles"

    if setup_H is not None and setup_dims is not None:
        sample_frames = [
            filter_court_player_detections(dets, setup_H, setup_dims, vh, vw, mode=resolved_mode)
            for dets in raw_dets_list
        ]
    else:
        sample_frames = [
            filter_image_player_detections(dets, vh, vw, mode=resolved_mode, play_axis=play_axis)
            for dets in raw_dets_list
        ]
    seed_dims = setup_dims if setup_H is not None else None
    best_seed = select_best_seed_frame_dets(sample_frames, mode=resolved_mode, dims_m=seed_dims, play_axis=play_axis) if sample_frames else []
    anchor_frame = (
        next((i for i, ds in zip(sampled_indices, sample_frames) if ds is best_seed), sampled_indices[0])
        if best_seed
        else sampled_indices[0]
    )
    nearby_samples = [ds for _idx_s, ds in zip(sampled_indices, sample_frames) if ds is not best_seed]
    merged_seed = (
        recover_missing_players_from_neighbors(best_seed, nearby_samples, mode=resolved_mode, dims_m=seed_dims, play_axis=play_axis)
        if best_seed
        else []
    )
    players_init = (
        auto_init_players_from_detections(merged_seed, mode=resolved_mode, dims_m=seed_dims, fill_missing=False, play_axis=play_axis)
        if merged_seed
        else []
    )

    return {
        "ok": True,
        "mode": resolved_mode,
        "auto_detected_mode": bool(req_mode == "auto" and mode_info and mode_info.get("frames_evaluated", 0) > 0),
        "mode_votes": mode_info,
        "width": vw,
        "height": vh,
        "fps": fps,
        "frames": n,
        "durationSec": round(n / max(1.0, fps), 2),
        "transcoded": transcoded,
        "codec": codec,
        "calib_points": [],
        "fallback_manual": False,
        "best_frame_idx": anchor_frame,
        "anchor_frame_idx": anchor_frame if players_init else None,
        "detection_score": 1.0,
        "initial_players": players_init,
    }
