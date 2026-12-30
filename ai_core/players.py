from __future__ import annotations
import argparse
import json
import math
import pathlib
import sys
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np
from ai_core.court import calibrate_court

POSE_WEIGHTS_FILENAME = "yolo11n-pose.pt"
HIGH_ACC_POSE_WEIGHTS_FILENAME = "yolo11s-pose.pt"
COMPACT_POSE_INDICES: Tuple[int, ...] = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
_YOLO_POSE_MODEL_CACHE: Dict[str, Any] = {}


def extract_compact_pose_px(
    keypoints: Optional[List[List[float]]],
    min_kp_conf: float = 0.28,
) -> Optional[List[Optional[List[float]]]]:
    """Extract 13 key body joints (nose, shoulders, elbows, wrists, hips, knees, ankles) in pixel space."""
    if not keypoints or len(keypoints) < 17:
        return None
    out: List[Optional[List[float]]] = []
    valid_count = 0
    for idx in COMPACT_POSE_INDICES:
        kp = keypoints[idx]
        if len(kp) >= 3 and float(kp[2]) >= min_kp_conf and float(kp[0]) > 1.0 and float(kp[1]) > 1.0:
            out.append([round(float(kp[0]), 1), round(float(kp[1]), 1)])
            valid_count += 1
        else:
            out.append(None)
    return out if valid_count >= 3 else None


def _ensure_torch_numpy_bridge() -> None:
    """Bridge PyTorch 2.3 (compiled against NumPy 1.x) with NumPy 2.x without package downgrades."""
    warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")
    import torch

    if getattr(torch, "_badminton_np_patched", False):
        return
    _orig = torch.from_numpy
    dtype_map = {
        np.dtype("float32"): torch.float32,
        np.dtype("float64"): torch.float64,
        np.dtype("uint8"): torch.uint8,
        np.dtype("int64"): torch.int64,
        np.dtype("int32"): torch.int32,
        np.dtype("int16"): torch.int16,
        np.dtype("bool"): torch.bool,
    }

    def _safe_from_numpy(arr: np.ndarray) -> Any:
        try:
            return _orig(arr)
        except RuntimeError:
            arr_c = np.ascontiguousarray(arr)
            tdtype = dtype_map.get(arr_c.dtype, torch.float32)
            if arr_c.size == 0:
                return torch.empty(arr_c.shape, dtype=tdtype)
            return torch.frombuffer(bytearray(arr_c.tobytes()), dtype=tdtype).reshape(arr_c.shape).clone()

    import ctypes

    rev_dtype_map = {v: k for k, v in dtype_map.items()}

    def _safe_to_numpy(tensor: Any) -> np.ndarray:
        t_c = tensor.detach().cpu().contiguous()
        np_dt = rev_dtype_map.get(t_c.dtype)
        if np_dt is None:
            t_c = t_c.to(torch.float32)
            np_dt = np.dtype("float32")
        nbytes = t_c.numel() * t_c.element_size()
        if nbytes == 0:
            return np.empty(tuple(t_c.shape), dtype=np_dt)
        buf = (ctypes.c_char * nbytes).from_address(t_c.data_ptr())
        return np.frombuffer(buf, dtype=np_dt).reshape(tuple(t_c.shape)).copy()

    torch.from_numpy = _safe_from_numpy
    torch.Tensor.numpy = _safe_to_numpy
    torch._badminton_np_patched = True


def require_yolo_pose_model(weights_dir: Optional[pathlib.Path] = None) -> Any:
    """Load real YOLO-Pose model; prefer yolo11s-pose on CUDA when present, fail loudly if missing."""
    root = pathlib.Path(__file__).resolve().parent.parent
    wdir = weights_dir if weights_dir is not None else (root / "weights")
    high_acc_file = wdir / HIGH_ACC_POSE_WEIGHTS_FILENAME
    std_file = wdir / POSE_WEIGHTS_FILENAME
    if not std_file.exists() and not high_acc_file.exists():
        raise FileNotFoundError(f"Thiếu weights/{POSE_WEIGHTS_FILENAME}, chạy make weights")

    _ensure_torch_numpy_bridge()
    from ultralytics import YOLO
    import torch

    is_cuda = bool(torch.cuda.is_available())
    if is_cuda and high_acc_file.exists():
        weights_file = high_acc_file
    elif std_file.exists():
        weights_file = std_file
    else:
        raise FileNotFoundError(f"Thiếu weights/{POSE_WEIGHTS_FILENAME}, chạy make weights")

    key = str(weights_file.resolve())
    if key in _YOLO_POSE_MODEL_CACHE:
        return _YOLO_POSE_MODEL_CACHE[key]
    if is_cuda and weights_file.name == HIGH_ACC_POSE_WEIGHTS_FILENAME:
        print(f"STATUS:Sử dụng mô hình tư thế độ chính xác cao ({weights_file.name}) trên GPU...", flush=True)
    model = YOLO(key)
    if is_cuda:
        try:
            model.to("cuda")
        except Exception:
            pass
    _YOLO_POSE_MODEL_CACHE[key] = model
    return model


def select_foot_point(
    bbox_px: List[float],
    keypoints: Optional[List[List[float]]] = None,
    min_kp_conf: float = 0.4,
) -> Tuple[float, float, bool]:
    """Select foot point from COCO ankle keypoints (15, 16) with fallback to bbox bottom-center."""
    x1, _y1, x2, y2 = bbox_px
    bx = (x1 + x2) * 0.5
    by = float(y2)
    if keypoints and len(keypoints) >= 17:
        valid_ankles = [
            (float(keypoints[idx][0]), float(keypoints[idx][1]))
            for idx in (15, 16)
            if len(keypoints[idx]) >= 3
            and float(keypoints[idx][2]) >= min_kp_conf
            and float(keypoints[idx][0]) > 1.0
            and float(keypoints[idx][1]) > 1.0
        ]
        if len(valid_ankles) == 2:
            fx = (valid_ankles[0][0] + valid_ankles[1][0]) * 0.5
            fy = (valid_ankles[0][1] + valid_ankles[1][1]) * 0.5
            return round(fx, 2), round(fy, 2), True
        if len(valid_ankles) == 1:
            fx = 0.65 * valid_ankles[0][0] + 0.35 * bx
            fy = 0.75 * valid_ankles[0][1] + 0.25 * by
            return round(fx, 2), round(fy, 2), True

    return round(bx, 2), round(by, 2), False


def select_wrist_points(
    bbox_px: List[float],
    keypoints: Optional[List[List[float]]] = None,
    min_kp_conf: float = 0.30,
) -> List[List[float]]:
    """Select all visible wrist keypoints (COCO 9, 10) sorted highest-first, or upper-body fallback."""
    wrists = _observed_wrists(keypoints, min_kp_conf)
    if wrists:
        return sorted(wrists.values(), key=lambda wrist: wrist[1])
    x1, y1, x2, y2 = bbox_px
    return [[round((x1 + x2) * 0.5, 2), round(y1 + (y2 - y1) * 0.3, 2)]]


def _observed_wrists(
    keypoints: Optional[List[List[float]]],
    min_kp_conf: float = 0.30,
) -> Dict[int, List[float]]:
    if keypoints and len(keypoints) >= 11:
        return {
            idx: [round(float(keypoints[idx][0]), 2), round(float(keypoints[idx][1]), 2)]
            for idx in (9, 10)
            if len(keypoints[idx]) >= 3
            and float(keypoints[idx][2]) >= min_kp_conf
            and float(keypoints[idx][0]) > 1.0
            and float(keypoints[idx][1]) > 1.0
        }
    return {}


def select_wrist_point(
    bbox_px: List[float],
    keypoints: Optional[List[List[float]]] = None,
    min_kp_conf: float = 0.35,
) -> Tuple[float, float]:
    """Select active racket/wrist keypoint (COCO 9, 10) or upper-body fallback."""
    pts = select_wrist_points(bbox_px, keypoints=keypoints, min_kp_conf=min_kp_conf)
    return float(pts[0][0]), float(pts[0][1])


def select_shoulder_y(
    keypoints: Optional[List[List[float]]] = None,
    min_kp_conf: float = 0.30,
) -> Optional[float]:
    """Return mean shoulder vertical pixel position (COCO 5, 6) when confident."""
    if not keypoints or len(keypoints) < 7:
        return None
    ys = [
        float(keypoints[idx][1])
        for idx in (5, 6)
        if len(keypoints[idx]) >= 3 and float(keypoints[idx][2]) >= min_kp_conf and float(keypoints[idx][1]) > 1.0
    ]
    if not ys:
        return None
    return round(sum(ys) / len(ys), 2)


def px_to_court_m(H: np.ndarray, px: float, py: float) -> Tuple[float, float]:
    vec = H @ np.array([px, py, 1.0], dtype=np.float64)
    w = float(vec[2]) if abs(float(vec[2])) > 1e-9 else 1e-9
    return round(float(vec[0] / w), 3), round(float(vec[1] / w), 3)


def _is_seated_sideline_spectator(
    keypoints: Optional[List[List[float]]],
    xm: float,
    w: float,
) -> bool:
    """Detect seated bench spectators outside the sidelines using shoulder-hip-ankle vertical compression."""
    if -0.15 <= xm <= w + 0.15:
        return False
    if not keypoints or len(keypoints) < 17:
        return False
    sh_y = [float(keypoints[k][1]) for k in (5, 6) if len(keypoints[k]) >= 3 and float(keypoints[k][2]) >= 0.30]
    hp_y = [float(keypoints[k][1]) for k in (11, 12) if len(keypoints[k]) >= 3 and float(keypoints[k][2]) >= 0.30]
    ak_y = [float(keypoints[k][1]) for k in (15, 16) if len(keypoints[k]) >= 3 and float(keypoints[k][2]) >= 0.30]
    if not (sh_y and hp_y and ak_y):
        return False
    torso_h = max(1.0, (sum(hp_y) / len(hp_y)) - (sum(sh_y) / len(sh_y)))
    leg_dy = (sum(ak_y) / len(ak_y)) - (sum(hp_y) / len(hp_y))
    return leg_dy < 0.65 * torso_h


def is_inside_court_polygon(
    foot_court_m: Tuple[float, float],
    dims_m: Dict[str, float],
    margin_m: float = 0.75,
    bbox_px: Optional[List[float]] = None,
    vh: int = 0,
    vw: int = 0,
    keypoints: Optional[List[List[float]]] = None,
) -> bool:
    xm, ym = foot_court_m
    w = float(dims_m["width"])
    l = float(dims_m["length"])
    bh = (float(bbox_px[3]) - float(bbox_px[1])) if (bbox_px and len(bbox_px) >= 4) else 0.0
    bw = (float(bbox_px[2]) - float(bbox_px[0])) if (bbox_px and len(bbox_px) >= 4) else 0.0

    # Reject oversized close-up camera cut detections
    if vh > 0 and bh > vh * 0.52:
        return False
    if vw > 0 and vh > 0 and bh > vh * 0.44 and bw > vw * 0.38:
        return False
    if _is_seated_sideline_spectator(keypoints, xm, w):
        return False

    # Tighter sideline margin avoids grabbing players on adjacent club courts
    margin_x = min(margin_m, 1.05) if (ym >= 6.7 and bh >= vh * 0.22 and vh > 0) else min(margin_m, 0.70)
    margin_y = max(margin_m, 1.45)
    far_jump_smash = (
        vh > 0
        and (-0.35 <= xm <= w + 0.35)
        and (-2.2 <= ym < -margin_y)
        and (vh * 0.12 <= bh <= vh * 0.34)
    )
    if not ((-margin_x <= xm <= w + margin_x) and (far_jump_smash or (-margin_y <= ym <= l + margin_y))):
        return False
    # Reject tiny distant walkers or bench spectators outside court lines
    if bbox_px is not None and vh > 0:
        if (xm < -0.20 or xm > w + 0.20) and bh < vh * 0.22:
            return False
        if ym >= 6.7 and bh < vh * 0.09:
            return False
    return True


def is_closeup_cut_frame(dets: List[Dict[str, Any]], vh: int, vw: int) -> bool:
    """Return True when raw detections indicate a zoomed/close-up camera cut instead of full-court play."""
    if vh <= 0 or vw <= 0:
        return False
    for d in dets:
        b = d.get("bbox_px")
        if not b or len(b) < 4:
            continue
        bw = float(b[2]) - float(b[0])
        bh = float(b[3]) - float(b[1])
        cx = (float(b[0]) + float(b[2])) * 0.5
        if bh > vh * 0.54 and 0.04 * vw <= cx <= 0.96 * vw:
            return True
    return False


def _is_seated_person_px(keypoints: Optional[List[List[float]]]) -> bool:
    """Detect seated persons from shoulder-hip-ankle vertical compression."""
    if not keypoints or len(keypoints) < 17:
        return False
    sh_y = [float(keypoints[k][1]) for k in (5, 6) if len(keypoints[k]) >= 3 and float(keypoints[k][2]) >= 0.30]
    hp_y = [float(keypoints[k][1]) for k in (11, 12) if len(keypoints[k]) >= 3 and float(keypoints[k][2]) >= 0.30]
    ak_y = [float(keypoints[k][1]) for k in (15, 16) if len(keypoints[k]) >= 3 and float(keypoints[k][2]) >= 0.30]
    if not (sh_y and hp_y and ak_y):
        return False
    torso_h = max(1.0, (sum(hp_y) / len(hp_y)) - (sum(sh_y) / len(sh_y)))
    leg_dy = (sum(ak_y) / len(ak_y)) - (sum(hp_y) / len(hp_y))
    return leg_dy < 0.62 * torso_h


def filter_image_player_detections(
    dets: List[Dict[str, Any]],
    vh: int,
    vw: int,
    mode: str = "doubles",
    play_axis: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Filter raw detections to active on-screen players without court homography."""
    if is_closeup_cut_frame(dets, vh, vw):
        return []
    expected_count = 4 if mode == "doubles" else 2
    candidates: List[Tuple[float, Dict[str, Any]]] = []
    for d in dets:
        b = d.get("bbox_px")
        if not b or len(b) < 4:
            continue
        det_conf = float(d.get("conf", 0.8))
        if det_conf < 0.16:
            continue
        bw = max(1.0, float(b[2]) - float(b[0]))
        bh = max(1.0, float(b[3]) - float(b[1]))
        cx = (float(b[0]) + float(b[2])) * 0.5
        if vh > 0 and (bh < vh * 0.085 or bh > vh * 0.54):
            continue
        if vw > 0 and (cx < vw * 0.04 or cx > vw * 0.96) and bh < vh * 0.28:
            continue
        if vw > 0 and (cx < vw * 0.16 or cx > vw * 0.84 or (vh > 0 and bh < vh * 0.24)) and _is_seated_person_px(d.get("keypoints")):
            continue

        fx, fy, used_ankle = select_foot_point(b, d.get("keypoints"))
        wrists = select_wrist_points(b, d.get("keypoints"))
        shoulder_y = select_shoulder_y(d.get("keypoints"))
        entry = {
            "raw_track_id": d["raw_track_id"],
            "bbox_px": [round(float(v), 1) for v in b],
            "foot_px": [fx, fy],
            "wrist_px": wrists[0],
            "wrists_px": wrists,
            "observed_wrists": _observed_wrists(d.get("keypoints")),
            "shoulder_y_px": shoulder_y,
            "pose_px": extract_compact_pose_px(d.get("keypoints")),
            "foot_court_m": None,
            "used_ankle": used_ankle,
            "conf": det_conf,
            "torso_sig": d.get("torso_sig"),
            "app_sig": d.get("app_sig"),
        }
        centrality = 1.0 - abs((cx / max(1.0, float(vw))) - 0.5) * 1.4
        upright = 0.25 if bh >= bw * 1.05 else -0.35
        size_bonus = min(0.6, bh / max(1.0, float(vh)) * 1.6)
        corridor_pen = 0.0
        if play_axis is not None:
            cross_d = abs(play_axis.cross_pos(fx, fy))
            corridor_pen = 0.35 * max(0.0, cross_d / max(80.0, float(vh) * 0.45) - 1.0)
        score = centrality * 1.4 + upright + size_bonus + det_conf - corridor_pen
        candidates.append((score, entry))

    if len(candidates) <= expected_count:
        return [c[1] for c in candidates]

    candidates.sort(key=lambda item: item[0], reverse=True)
    per_side = 2 if mode == "doubles" else 1
    if play_axis is not None:
        near = [c[1] for c in candidates if play_axis.signed_pos(c[1]["foot_px"][0], c[1]["foot_px"][1]) >= 0.0]
        far = [c[1] for c in candidates if play_axis.signed_pos(c[1]["foot_px"][0], c[1]["foot_px"][1]) < 0.0]
    else:
        ys = sorted(c[1]["foot_px"][1] for c in candidates)
        split_y = max(vh * 0.44, min(vh * 0.66, ys[len(ys) // 2])) if vh > 0 else ys[len(ys) // 2]
        near = [c[1] for c in candidates if c[1]["foot_px"][1] >= split_y]
        far = [c[1] for c in candidates if c[1]["foot_px"][1] < split_y]
    chosen = near[:per_side] + far[:per_side]
    if len(chosen) < expected_count:
        chosen_ids = {id(x) for x in chosen}
        for _sc, entry in candidates:
            if id(entry) not in chosen_ids:
                chosen.append(entry)
                chosen_ids.add(id(entry))
                if len(chosen) >= expected_count:
                    break
    return chosen[:expected_count]


def filter_court_player_detections(
    dets: List[Dict[str, Any]],
    H: Optional[np.ndarray],
    dims_m: Optional[Dict[str, float]],
    vh: int,
    vw: int,
    mode: str = "doubles",
    margin_m: float = 0.95,
) -> List[Dict[str, Any]]:
    """Filter raw detections to valid active court players, skipping close-up camera cuts."""
    if H is None or dims_m is None:
        return filter_image_player_detections(dets, vh, vw, mode=mode)
    if is_closeup_cut_frame(dets, vh, vw):
        return []
    expected_count = 4 if mode == "doubles" else 2
    w_c = float(dims_m["width"])
    l_c = float(dims_m["length"])
    filtered: List[Dict[str, Any]] = []
    for d in dets:
        fx, fy, used_ankle = select_foot_point(d["bbox_px"], d.get("keypoints"))
        wrists = select_wrist_points(d["bbox_px"], d.get("keypoints"))
        shoulder_y = select_shoulder_y(d.get("keypoints"))
        cm = px_to_court_m(H, fx, fy)
        if not is_inside_court_polygon(
            cm, dims_m, margin_m=margin_m, bbox_px=d["bbox_px"], vh=vh, vw=vw, keypoints=d.get("keypoints")
        ):
            continue
        strictly_inside = (0.0 <= cm[0] <= w_c) and (0.0 <= cm[1] <= l_c)
        det_conf = float(d.get("conf", 0.8))
        if det_conf < 0.14:
            continue
        if not strictly_inside and det_conf < 0.28:
            continue
        filtered.append(
            {
                "raw_track_id": d["raw_track_id"],
                "bbox_px": [round(v, 1) for v in d["bbox_px"]],
                "foot_px": [fx, fy],
                "wrist_px": wrists[0],
                "wrists_px": wrists,
                "observed_wrists": _observed_wrists(d.get("keypoints")),
                "shoulder_y_px": shoulder_y,
                "pose_px": extract_compact_pose_px(d.get("keypoints")),
                "foot_court_m": [cm[0], cm[1]],
                "used_ankle": used_ankle,
                "conf": d["conf"],
                "torso_sig": d.get("torso_sig"),
                "app_sig": d.get("app_sig"),
            }
        )
    if len(filtered) > expected_count:
        filtered = select_active_court_players(filtered, dims_m, mode=mode)
    return filtered


def _torso_crop_from_keypoints(
    keypoints: Optional[List[List[float]]],
    bbox_px: List[float],
    vw: int,
    vh: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Compute tight jersey torso crop between shoulders (5, 6) and hips (11, 12) when confident."""
    if not keypoints or len(keypoints) < 13:
        return None
    sh_pts = [
        (float(keypoints[idx][0]), float(keypoints[idx][1]))
        for idx in (5, 6)
        if len(keypoints[idx]) >= 3 and float(keypoints[idx][2]) >= 0.30 and float(keypoints[idx][0]) > 1.0
    ]
    hip_pts = [
        (float(keypoints[idx][0]), float(keypoints[idx][1]))
        for idx in (11, 12)
        if len(keypoints[idx]) >= 3 and float(keypoints[idx][2]) >= 0.30 and float(keypoints[idx][0]) > 1.0
    ]
    if not sh_pts or not hip_pts:
        return None
    sy_top = min(p[1] for p in sh_pts)
    hy_bot = max(p[1] for p in hip_pts)
    if hy_bot <= sy_top + 6.0:
        return None
    xs = [p[0] for p in sh_pts + hip_pts]
    if max(xs) - min(xs) >= 8.0:
        span_x = max(xs) - min(xs)
        tx1 = min(xs) + 0.15 * span_x
        tx2 = max(xs) - 0.15 * span_x
    else:
        x1, _y1, x2, _y2 = bbox_px
        bw = max(1.0, x2 - x1)
        tx1 = x1 + 0.28 * bw
        tx2 = x2 - 0.28 * bw
    cx1 = max(0, min(vw - 1, int(round(tx1))))
    cx2 = max(cx1 + 1, min(vw, int(round(tx2))))
    cy1 = max(0, min(vh - 1, int(round(sy_top + 0.10 * (hy_bot - sy_top)))))
    cy2 = max(cy1 + 1, min(vh, int(round(hy_bot - 0.10 * (hy_bot - sy_top)))))
    return cx1, cy1, cx2, cy2


def extract_torso_signature(
    frame_bgr: Optional[np.ndarray],
    bbox_px: List[float],
    keypoints: Optional[List[List[float]]] = None,
) -> Optional[List[float]]:
    """Extract an 11D saturation-weighted HSV + luminance signature from the player's jersey torso."""
    if frame_bgr is None or len(bbox_px) < 4:
        return None
    vh, vw = frame_bgr.shape[:2]
    kp_box = _torso_crop_from_keypoints(keypoints, bbox_px, vw, vh)
    if kp_box is not None:
        cx1, cy1, cx2, cy2 = kp_box
    else:
        x1, y1, x2, y2 = bbox_px
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        cx1 = max(0, min(vw - 1, int(round(x1 + 0.26 * bw))))
        cx2 = max(cx1 + 1, min(vw, int(round(x2 - 0.26 * bw))))
        cy1 = max(0, min(vh - 1, int(round(y1 + 0.18 * bh))))
        cy2 = max(cy1 + 1, min(vh, int(round(y1 + 0.48 * bh))))
    patch = frame_bgr[cy1:cy2, cx1:cx2]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0].astype(np.int32)
    s_ch = hsv[:, :, 1].astype(np.float32) / 255.0
    v_ch = hsv[:, :, 2].astype(np.float32) / 255.0
    h_bins = np.clip((h_ch * 8) // 180, 0, 7).ravel()
    hist_w = np.bincount(h_bins, weights=s_ch.ravel(), minlength=8).astype(np.float64)
    n_pix = max(1.0, float(patch.shape[0] * patch.shape[1]))
    hist_w /= n_pix
    sig = [round(float(x), 4) for x in hist_w]
    sig.extend([round(float(s_ch.mean()), 4), round(float(v_ch.mean()), 4), round(float(v_ch.std()), 4)])
    return sig


def _appearance_distance(sig_a: Optional[List[float]], sig_b: Optional[List[float]]) -> float:
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    if len(sig_a) == 11:
        # 8 Hue-saturation bins + mean_S + mean_V (luminance) + std_V
        weights = [1.6] * 8 + [1.2, 2.6, 0.6]
    else:
        weights = [2.6, 1.2, 1.2, 1.2, 1.8, 2.4, 0.6][: len(sig_a)]
    return math.sqrt(sum(w * (a - b) ** 2 for w, a, b in zip(weights, sig_a, sig_b)))


def _court_interior_score(
    foot_court_m: List[float] | Tuple[float, float],
    dims_m: Optional[Dict[str, float]],
    conf: float = 0.8,
) -> float:
    xm, ym = float(foot_court_m[0]), float(foot_court_m[1])
    w = float(dims_m["width"]) if dims_m and "width" in dims_m else 6.1
    l = float(dims_m["length"]) if dims_m and "length" in dims_m else 13.4
    inside_strict = (-0.25 <= xm <= w + 0.25) and (-0.35 <= ym <= l + 0.35)
    dx = max(0.0, -xm, xm - w)
    dy = max(0.0, -ym, ym - l)
    return (10.0 if inside_strict else 0.0) + float(conf) - (dx + dy) * 2.5


def select_active_court_players(
    dets: List[Dict[str, Any]],
    dims_m: Dict[str, float],
    mode: str = "doubles",
) -> List[Dict[str, Any]]:
    """Prioritize players inside the court lines balanced across near/far half-courts over sideline spectators."""
    expected_count = 4 if mode == "doubles" else 2
    if len(dets) <= expected_count:
        return list(dets)
    per_side = 2 if mode == "doubles" else 1
    scored = sorted(
        dets,
        key=lambda d: _court_interior_score(d["foot_court_m"], dims_m, d.get("conf", 0.8)),
        reverse=True,
    )
    near = [d for d in scored if d["foot_court_m"][1] >= 6.7]
    far = [d for d in scored if d["foot_court_m"][1] < 6.7]
    chosen = near[:per_side] + far[:per_side]
    if len(chosen) < expected_count:
        chosen_ids = {id(d) for d in chosen}
        for d in scored:
            if id(d) not in chosen_ids:
                chosen.append(d)
                chosen_ids.add(id(d))
                if len(chosen) >= expected_count:
                    break
    return chosen[:expected_count]


def _zone_hsv_feature(
    frame_bgr: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> Optional[List[float]]:
    """Extract illumination-tolerant circular hue histogram + chroma feature from a BGR crop."""
    fh, fw = frame_bgr.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(fw, x2), min(fh, y2)
    if cx2 - cx1 < 5 or cy2 - cy1 < 5:
        return None
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.float32).reshape(-1)
    s = hsv[:, :, 1].astype(np.float32).reshape(-1)
    v = hsv[:, :, 2].astype(np.float32).reshape(-1)

    # Suppress very dark floor shadows; emphasize chromatic fabric pixels
    valid = v >= 24.0
    if int(np.count_nonzero(valid)) < 8:
        valid = np.ones_like(v, dtype=bool)
    hv = h[valid]
    sv = s[valid]
    vv = v[valid]

    angles = hv * (2.0 * math.pi / 180.0)
    sat_w = np.clip(sv / 255.0, 0.05, 1.0)
    cos_h = float(np.average(np.cos(angles), weights=sat_w))
    sin_h = float(np.average(np.sin(angles), weights=sat_w))
    mean_s = float(np.mean(sv) / 255.0)
    mean_v = float(np.mean(vv) / 255.0)

    chroma_mask = (sv >= 28.0) & (vv >= 28.0)
    chroma_frac = float(np.mean(chroma_mask))
    hist = np.zeros(8, dtype=np.float32)
    if int(np.count_nonzero(chroma_mask)) >= 4:
        bins = np.clip((hv[chroma_mask] / 180.0 * 8.0).astype(np.int32), 0, 7)
        np.add.at(hist, bins, 1.0)
        hist /= float(np.sum(hist))
    return [round(cos_h, 4), round(sin_h, 4), round(mean_s, 4), round(mean_v, 4), round(chroma_frac, 4)] + [
        round(float(b), 4) for b in hist
    ]


def extract_player_appearance(
    frame_bgr: np.ndarray,
    bbox_px: List[float],
    keypoints: Optional[List[List[float]]] = None,
) -> Optional[Dict[str, List[float]]]:
    """Extract scale-invariant HSV features for torso (jersey), shorts, and shoes."""
    if frame_bgr is None or frame_bgr.size == 0 or len(bbox_px) < 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox_px]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 10.0 or bh < 18.0:
        return None

    # Torso bounds from shoulders (5,6) and hips (11,12) with bbox fallback
    tx1, ty1, tx2, ty2 = x1 + bw * 0.24, y1 + bh * 0.18, x1 + bw * 0.76, y1 + bh * 0.48
    sx1, sy1, sx2, sy2 = x1 + bw * 0.26, y1 + bh * 0.48, x1 + bw * 0.74, y1 + bh * 0.70
    fx1, fy1, fx2, fy2 = x1 + bw * 0.22, y1 + bh * 0.74, x1 + bw * 0.78, y1 + bh * 0.98

    if keypoints and len(keypoints) >= 17:
        sh = [
            (float(keypoints[k][0]), float(keypoints[k][1]))
            for k in (5, 6)
            if len(keypoints[k]) >= 3 and float(keypoints[k][2]) >= 0.30 and float(keypoints[k][0]) > 1.0
        ]
        hp = [
            (float(keypoints[k][0]), float(keypoints[k][1]))
            for k in (11, 12)
            if len(keypoints[k]) >= 3 and float(keypoints[k][2]) >= 0.30 and float(keypoints[k][0]) > 1.0
        ]
        kn = [
            (float(keypoints[k][0]), float(keypoints[k][1]))
            for k in (13, 14)
            if len(keypoints[k]) >= 3 and float(keypoints[k][2]) >= 0.30 and float(keypoints[k][0]) > 1.0
        ]
        if len(sh) == 2 and len(hp) == 2:
            sh_y = min(sh[0][1], sh[1][1])
            hp_y = max(hp[0][1], hp[1][1])
            xs_c = [sh[0][0], sh[1][0], hp[0][0], hp[1][0]]
            lx, rx = min(xs_c), max(xs_c)
            if rx - lx >= 8.0 and hp_y - sh_y >= 10.0:
                tx1, ty1, tx2, ty2 = lx + (rx - lx) * 0.12, sh_y + (hp_y - sh_y) * 0.10, rx - (rx - lx) * 0.12, hp_y
        if len(hp) == 2 and len(kn) >= 1:
            hp_y = min(hp[0][1], hp[1][1])
            kn_y = max(p[1] for p in kn)
            if kn_y - hp_y >= 6.0:
                sy1, sy2 = hp_y, kn_y
                fy1 = max(fy1, kn_y)

    zones: Dict[str, List[float]] = {}
    t_feat = _zone_hsv_feature(frame_bgr, int(tx1), int(ty1), int(tx2), int(ty2))
    s_feat = _zone_hsv_feature(frame_bgr, int(sx1), int(sy1), int(sx2), int(sy2))
    f_feat = _zone_hsv_feature(frame_bgr, int(fx1), int(fy1), int(fx2), int(fy2))
    if t_feat is not None:
        zones["torso"] = t_feat
    if s_feat is not None:
        zones["shorts"] = s_feat
    if f_feat is not None:
        zones["shoes"] = f_feat
    return zones or None


def _zone_appearance_dist(za: Optional[List[float]], zb: Optional[List[float]]) -> Optional[float]:
    if not za or not zb or len(za) < 13 or len(zb) < 13:
        return None
    chroma_a, chroma_b = za[4], zb[4]
    hue_dist = math.hypot(za[0] - zb[0], za[1] - zb[1]) * 0.5  # [0, 1]
    sat_dist = abs(za[2] - zb[2])
    val_dist = abs(za[3] - zb[3])
    chroma_weight = min(1.0, max(chroma_a, chroma_b) * 1.4)
    hist_l1 = sum(abs(a - b) for a, b in zip(za[5:13], zb[5:13])) * 0.5  # [0, 1]
    return float(
        (hue_dist * 0.90 + hist_l1 * 0.95) * chroma_weight
        + abs(chroma_a - chroma_b) * 0.45
        + sat_dist * 0.65
        + val_dist * 0.25
    )


def _player_appearance_distance(
    app_a: Optional[Dict[str, List[float]]],
    app_b: Optional[Dict[str, List[float]]],
) -> Optional[float]:
    if not app_a or not app_b:
        return None
    weights = (("torso", 0.55), ("shorts", 0.30), ("shoes", 0.15))
    total_w = 0.0
    total_d = 0.0
    for key, w in weights:
        d = _zone_appearance_dist(app_a.get(key), app_b.get(key))
        if d is not None:
            total_w += w
            total_d += w * d
    if total_w <= 0.0:
        return None
    return float(total_d / total_w)


def _sig_appearance_distance(
    ref: Optional[Dict[str, Any]],
    cand: Optional[Dict[str, Any]],
) -> float:
    """Compare two detection/anchor bundles using multi-zone app_sig first, falling back to torso_sig."""
    if not ref or not cand:
        return 0.0
    d_app = _player_appearance_distance(ref.get("app_sig"), cand.get("app_sig"))
    if d_app is not None:
        return d_app
    t_a = ref.get("torso_sig")
    t_b = cand.get("torso_sig")
    if t_a and t_b:
        return _appearance_distance(t_a, t_b)
    return 0.0


def detect_players_yolo_batch(
    frames_bgr: List[np.ndarray],
    yolo_model: Any,
    imgsz: Optional[int] = None,
) -> List[List[Dict[str, Any]]]:
    """Run batch YOLO-Pose detection across multiple BGR frames and extract keypoints/jersey signatures."""
    if not frames_bgr:
        return []
    import torch

    vh, vw = frames_bgr[0].shape[:2]
    is_cuda = bool(torch.cuda.is_available())
    if imgsz is not None:
        target_sz = imgsz
    elif is_cuda and max(vw, vh) >= 480:
        target_sz = 1280
    elif max(vw, vh) >= 800:
        target_sz = 960
    else:
        target_sz = 640
    dev = 0 if is_cuda else "cpu"
    predict_kwargs: Dict[str, Any] = {
        "conf": 0.14,
        "iou": 0.45,
        "imgsz": target_sz,
        "device": dev,
        "verbose": False,
    }
    if is_cuda:
        predict_kwargs["half"] = True
    with torch.inference_mode():
        results = yolo_model.predict(frames_bgr, **predict_kwargs)
    batch_dets: List[List[Dict[str, Any]]] = []
    for f_idx, frame_bgr in enumerate(frames_bgr):
        dets: List[Dict[str, Any]] = []
        res = results[f_idx] if results and f_idx < len(results) else None
        if res is not None and res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes
            kps = res.keypoints
            xyxy_list = boxes.xyxy.tolist()
            conf_list = boxes.conf.tolist()
            cls_list = boxes.cls.tolist()
            kp_all = kps.data.tolist() if (kps is not None and kps.data is not None) else None
            for i in range(len(xyxy_list)):
                if int(cls_list[i]) != 0:
                    continue
                b = [float(x) for x in xyxy_list[i]]
                conf = float(conf_list[i])
                kp_list = kp_all[i] if kp_all is not None and i < len(kp_all) else None
                torso_sig = extract_torso_signature(frame_bgr, b, keypoints=kp_list)
                app_sig = extract_player_appearance(frame_bgr, b, keypoints=kp_list)
                dets.append(
                    {
                        "raw_track_id": i + 1,
                        "bbox_px": b,
                        "keypoints": kp_list,
                        "conf": round(conf, 3),
                        "torso_sig": torso_sig,
                        "app_sig": app_sig,
                    }
                )
        batch_dets.append(dets)
    return batch_dets


def detect_players_yolo_frame(
    frame_bgr: np.ndarray,
    yolo_model: Any,
    imgsz: Optional[int] = None,
) -> List[Dict[str, Any]]:
    return detect_players_yolo_batch([frame_bgr], yolo_model, imgsz=imgsz)[0]


def detect_match_mode_from_frames(
    frame_dets_list: List[List[Dict[str, Any]]],
    H_outer: Optional[np.ndarray],
    outer_dims_m: Optional[Dict[str, float]],
    vh: int,
    vw: int,
    play_axis: Optional[Any] = None,
) -> Dict[str, Any]:
    """Infer whether match video is singles (1v1) or doubles (2v2) by voting across sampled frames."""
    singles_votes = 0.0
    doubles_votes = 0.0
    near_counts: List[int] = []
    far_counts: List[int] = []
    tot_counts: List[int] = []
    frames_evaluated = 0
    if H_outer is None and play_axis is None and frame_dets_list:
        from ai_core.multi_view import estimate_play_axis
        play_axis = estimate_play_axis(frame_dets_list, vw, vh)

    for dets in frame_dets_list:
        if not dets or is_closeup_cut_frame(dets, vh, vw):
            continue
        if H_outer is None or outer_dims_m is None:
            filt_px = filter_image_player_detections(dets, vh, vw, mode="doubles", play_axis=play_axis)
            pts_px: List[Tuple[float, float, float]] = []
            for fp in filt_px:
                if float(fp.get("conf", 0.0)) < 0.25:
                    continue
                fx, fy = fp["foot_px"]
                bh = max(40.0, float(fp["bbox_px"][3] - fp["bbox_px"][1]))
                if any(math.hypot(fx - px, fy - py) < 0.35 * max(bh, pbh) for px, py, pbh in pts_px):
                    continue
                pts_px.append((fx, fy, bh))
            if not pts_px:
                continue
            frames_evaluated += 1
            if play_axis is not None:
                near_pts = [p for p in pts_px if play_axis.signed_pos(p[0], p[1]) >= 0.0]
                far_pts = [p for p in pts_px if play_axis.signed_pos(p[0], p[1]) < 0.0]
            else:
                ys = sorted(p[1] for p in pts_px)
                split_y = vh * 0.55 if (len(ys) == 1 or max(ys) - min(ys) < vh * 0.08) else (min(ys) + max(ys)) * 0.5
                near_pts = [p for p in pts_px if p[1] >= split_y]
                far_pts = [p for p in pts_px if p[1] < split_y]
            if near_pts:
                max_nb = max(p[2] for p in near_pts)
                near_pts = [p for p in near_pts if p[2] >= 0.65 * max_nb]
            if far_pts:
                max_fb = max(p[2] for p in far_pts)
                far_pts = [p for p in far_pts if p[2] >= 0.65 * max_fb]
            near_c = len(near_pts)
            far_c = len(far_pts)
        else:
            pts_m: List[Tuple[float, float]] = []
            for d in dets:
                if float(d.get("conf", 0.0)) < 0.25:
                    continue
                b = d.get("bbox_px")
                if not b or len(b) < 4:
                    continue
                fx, fy, _ = select_foot_point(b, d.get("keypoints"))
                xm, ym = px_to_court_m(H_outer, fx, fy)
                if not is_inside_court_polygon(
                    (xm, ym), outer_dims_m, margin_m=0.55, bbox_px=b, vh=vh, vw=vw, keypoints=d.get("keypoints")
                ):
                    continue
                if any(math.hypot(xm - px, ym - py) < 0.65 for px, py in pts_m):
                    continue
                pts_m.append((xm, ym))

            if not pts_m:
                continue
            frames_evaluated += 1
            near_c = sum(1 for _xm, ym in pts_m if ym >= 6.7)
            far_c = sum(1 for _xm, ym in pts_m if ym < 6.7)

        tot_c = near_c + far_c
        near_counts.append(near_c)
        far_counts.append(far_c)
        tot_counts.append(tot_c)
        if tot_c >= 3 or near_c >= 2 or far_c >= 2:
            doubles_votes += 1.5 if tot_c >= 4 else 1.0
        else:
            singles_votes += 1.0 if (near_c == 1 and far_c == 1) else 0.5

    if frames_evaluated >= 3:
        doubles_frames = sum(
            1 for n_c, f_c, t_c in zip(near_counts, far_counts, tot_counts) if t_c >= 3 or n_c >= 2 or f_c >= 2
        )
        resolved = "doubles" if (doubles_frames / frames_evaluated) >= 0.50 else "singles"
    else:
        resolved = "singles" if (singles_votes > doubles_votes and frames_evaluated > 0) else "doubles"
    return {
        "mode": resolved,
        "singles_votes": round(singles_votes, 2),
        "doubles_votes": round(doubles_votes, 2),
        "frames_evaluated": frames_evaluated,
    }


def _split_near_far_dets(
    dets: List[Dict[str, Any]],
    play_axis: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not dets:
        return [], []
    if all(d.get("foot_court_m") is not None for d in dets):
        return (
            [d for d in dets if float(d["foot_court_m"][1]) >= 6.7],
            [d for d in dets if float(d["foot_court_m"][1]) < 6.7],
        )
    if play_axis is not None:
        near = [d for d in dets if d.get("foot_px") is not None and play_axis.signed_pos(d["foot_px"][0], d["foot_px"][1]) >= 0.0]
        far = [d for d in dets if d.get("foot_px") is not None and play_axis.signed_pos(d["foot_px"][0], d["foot_px"][1]) < 0.0]
        return near, far
    xs = sorted(float(d["foot_px"][0]) for d in dets if d.get("foot_px") is not None)
    ys = sorted(float(d["foot_px"][1]) for d in dets if d.get("foot_px") is not None)
    if not ys:
        return list(dets), []
    if len(xs) >= 2 and (xs[-1] - xs[0]) > 2.4 * max(1.0, ys[-1] - ys[0]):
        split_x = (xs[0] + xs[-1]) * 0.5
        return (
            [d for d in dets if d.get("foot_px") is not None and float(d["foot_px"][0]) >= split_x],
            [d for d in dets if d.get("foot_px") is not None and float(d["foot_px"][0]) < split_x],
        )
    split_y = (ys[0] + ys[-1]) * 0.5 if len(ys) >= 2 else ys[0] - 1.0
    near = [d for d in dets if d.get("foot_px") is not None and float(d["foot_px"][1]) >= split_y]
    far = [d for d in dets if d.get("foot_px") is not None and float(d["foot_px"][1]) < split_y]
    return near, far


def _det_quality_score(d: Dict[str, Any], dims_m: Optional[Dict[str, float]]) -> float:
    cm = d.get("foot_court_m")
    if cm is not None and dims_m is not None:
        return _court_interior_score(cm, dims_m, d.get("conf", 0.8))
    b = d.get("bbox_px")
    bh = max(1.0, float(b[3]) - float(b[1])) if (b and len(b) >= 4) else 100.0
    return float(d.get("conf", 0.8)) * 2.0 + min(2.0, bh / 200.0)


def auto_init_players_from_detections(
    first_frame_dets: List[Dict[str, Any]],
    mode: str = "doubles",
    dims_m: Optional[Dict[str, float]] = None,
    *,
    fill_missing: bool = True,
    play_axis: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Initialize 2 or 4 players from court or image-space detections."""
    palette = ["#2563EB", "#F59E0B", "#EC4899", "#8B5CF6"]
    default_names = ["A1", "A2", "B1", "B2"] if mode == "doubles" else ["A1", "B1"]

    near, far = _split_near_far_dets(first_frame_dets, play_axis=play_axis)
    near.sort(key=lambda d: _det_quality_score(d, dims_m), reverse=True)
    far.sort(key=lambda d: _det_quality_score(d, dims_m), reverse=True)

    per_side = 2 if mode == "doubles" else 1
    sort_x = lambda d: (
        float(d["foot_court_m"][0])
        if d.get("foot_court_m") is not None
        else (play_axis.cross_pos(d["foot_px"][0], d["foot_px"][1]) if play_axis is not None else float(d["foot_px"][0]))
    )
    chosen_near = sorted(near[:per_side], key=sort_x)
    chosen_far = sorted(far[:per_side], key=sort_x)

    while fill_missing and len(chosen_near) < per_side:
        idx = len(chosen_near)
        chosen_near.append({"foot_px": [200.0 + idx * 180.0, 500.0], "foot_court_m": [1.8 + idx * 2.5, 10.2] if dims_m else None})
    while fill_missing and len(chosen_far) < per_side:
        idx = len(chosen_far)
        chosen_far.append({"foot_px": [200.0 + idx * 180.0, 260.0], "foot_court_m": [1.8 + idx * 2.5, 3.2] if dims_m else None})

    init_list: List[Dict[str, Any]] = []
    combined = [(idx, d, "A") for idx, d in enumerate(chosen_near)] + [
        (idx, d, "B") for idx, d in enumerate(chosen_far, per_side)
    ]
    for idx, det, team in combined:
        item: Dict[str, Any] = {
            "id": f"p{idx + 1}" if mode == "doubles" else ("p1" if idx == 0 else "p3"),
            "name": default_names[idx],
            "team": team,
            "color": palette[idx % len(palette)],
            "click_px": list(det["foot_px"]),
        }
        if det.get("foot_court_m") is not None:
            item["init_court_m"] = list(det["foot_court_m"])
        init_list.append(item)
    return init_list


def _is_upright_det(d: Dict[str, Any]) -> bool:
    b = d.get("bbox_px")
    if not b or len(b) < 4:
        return True
    bw = max(1.0, float(b[2]) - float(b[0]))
    bh = max(1.0, float(b[3]) - float(b[1]))
    return bh >= bw * 1.05


def _pair_too_close(a: Dict[str, Any], b: Dict[str, Any], min_m: float = 0.7, min_bh_frac: float = 0.45) -> bool:
    if a.get("foot_court_m") is not None and b.get("foot_court_m") is not None:
        return math.hypot(
            a["foot_court_m"][0] - b["foot_court_m"][0],
            a["foot_court_m"][1] - b["foot_court_m"][1],
        ) < min_m
    if a.get("foot_px") is not None and b.get("foot_px") is not None:
        ba = a.get("bbox_px")
        bh = max(60.0, float(ba[3] - ba[1])) if (ba and len(ba) >= 4) else 120.0
        return math.hypot(a["foot_px"][0] - b["foot_px"][0], a["foot_px"][1] - b["foot_px"][1]) < bh * min_bh_frac
    return False


def select_best_seed_frame_dets(
    raw_frames: List[List[Dict[str, Any]]],
    mode: str = "doubles",
    dims_m: Optional[Dict[str, float]] = None,
    max_scan: int = 120,
    play_axis: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Scan frames to pick the frame with balanced, upright, well-separated near/far player coverage."""
    if not raw_frames:
        return []
    per_side = 2 if mode == "doubles" else 1
    expected_n = per_side * 2
    best_dets = raw_frames[0]
    best_score = -1e9
    scan_limit = min(len(raw_frames), max(max_scan, 40))
    indices = list(range(scan_limit))
    if len(raw_frames) > scan_limit:
        indices.extend(range(scan_limit, len(raw_frames), max(1, (len(raw_frames) - scan_limit) // 40)))
    for i_f in indices:
        dets = raw_frames[i_f]
        if not dets:
            continue
        near_all, far_all = _split_near_far_dets(dets, play_axis=play_axis)
        near = sorted(near_all, key=lambda d: _det_quality_score(d, dims_m), reverse=True)[:per_side]
        far = sorted(far_all, key=lambda d: _det_quality_score(d, dims_m), reverse=True)[:per_side]
        chosen = near + far
        balance_bonus = 60.0 if (len(near) == per_side and len(far) == per_side) else 0.0
        posture_bonus = sum(4.0 if _is_upright_det(d) else -6.0 for d in chosen)
        sep_penalty = 0.0
        for grp in (near, far):
            if len(grp) == 2 and _pair_too_close(grp[0], grp[1], min_m=0.7, min_bh_frac=0.45):
                sep_penalty += 12.0
        score = balance_bonus + posture_bonus - sep_penalty + len(chosen) * 20.0 + sum(
            _det_quality_score(d, dims_m) for d in chosen
        )
        if score > best_score:
            best_score = score
            best_dets = dets
            all_upright = all(_is_upright_det(d) for d in chosen)
            if len(near) == per_side and len(far) == per_side and len(chosen) == expected_n and all_upright and sep_penalty == 0.0 and i_f >= 1:
                break
    return best_dets


def recover_missing_players_from_neighbors(
    seed_dets: List[Dict[str, Any]],
    neighbor_frames: List[List[Dict[str, Any]]],
    mode: str = "doubles",
    dims_m: Optional[Dict[str, float]] = None,
    play_axis: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Fill missing player slots in seed_dets using nearby sampled frames when occlusion hides one player."""
    per_side = 2 if mode == "doubles" else 1
    near, far = _split_near_far_dets(seed_dets, play_axis=play_axis)
    if len(near) >= per_side and len(far) >= per_side:
        return list(seed_dets)

    use_court = dims_m is not None and all(d.get("foot_court_m") is not None for d in seed_dets)
    ref_split_y = (
        sorted(float(d["foot_px"][1]) for d in seed_dets if d.get("foot_px") is not None)[0]
        if (not use_court and any(d.get("foot_px") is not None for d in seed_dets))
        else 400.0
    )
    out = list(seed_dets)
    for half_flag, current_half in ((True, near), (False, far)):
        if len(current_half) >= per_side:
            continue
        best_cand: Optional[Dict[str, Any]] = None
        best_sc = -1e9
        for nf in neighbor_frames:
            for d in nf:
                if use_court and d.get("foot_court_m") is not None:
                    is_near = float(d["foot_court_m"][1]) >= 6.7
                elif play_axis is not None and d.get("foot_px") is not None:
                    is_near = play_axis.signed_pos(d["foot_px"][0], d["foot_px"][1]) >= 0.0
                elif d.get("foot_px") is not None:
                    is_near = float(d["foot_px"][1]) >= ref_split_y
                else:
                    continue
                if is_near != half_flag:
                    continue
                too_close = any(_pair_too_close(d, c, min_m=0.75, min_bh_frac=0.45) for c in current_half)
                same_app = any(
                    _sig_appearance_distance(c, d) < 0.22
                    for c in current_half
                    if c.get("app_sig") and d.get("app_sig")
                )
                if too_close and same_app:
                    continue
                sc = _det_quality_score(d, dims_m) + (3.0 if _is_upright_det(d) else -4.0)
                if not too_close:
                    sc += 5.0
                if sc > best_sc:
                    best_sc = sc
                    best_cand = d
        if best_cand is not None:
            out.append(best_cand)
            current_half.append(best_cand)
    return out


def _bbox_iou(b1: Optional[List[float]], b2: Optional[List[float]]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    if not b1 or not b2 or len(b1) < 4 or len(b2) < 4:
        return 0.0
    ix1 = max(float(b1[0]), float(b2[0]))
    iy1 = max(float(b1[1]), float(b2[1]))
    ix2 = min(float(b1[2]), float(b2[2]))
    iy2 = min(float(b1[3]), float(b2[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area1 = max(1.0, (float(b1[2]) - float(b1[0])) * (float(b1[3]) - float(b1[1])))
    area2 = max(1.0, (float(b2[2]) - float(b2[0])) * (float(b2[3]) - float(b2[1])))
    return inter / max(1.0, area1 + area2 - inter)


def _track_from_first_detection_px(
    frames_dets: List[List[Dict[str, Any]]],
    initial_players: List[Dict[str, Any]],
    stride_frames: int,
    *,
    exact_seed: bool = False,
    play_axis: Optional[Any] = None,
    mv_motion_model: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Dict[str, Any]]], int]:
    """Track players in image-pixel space along estimated play axis using damped vel, MV motion prior, IoU & HSV."""
    from scipy.optimize import linear_sum_assignment
    from ai_core.multi_view import estimate_play_axis
    from ai_core.player_motion import predict_next_px_pos

    if play_axis is None:
        play_axis = estimate_play_axis(frames_dets, 0, 0)

    first_dets = frames_dets[0] if exact_seed else next((fd for fd in frames_dets if fd), [])
    last_px: Dict[str, Tuple[float, float]] = {}
    last_box: Dict[str, Optional[List[float]]] = {p["id"]: None for p in initial_players}
    last_bh: Dict[str, float] = {p["id"]: 140.0 for p in initial_players}
    vel_px: Dict[str, Tuple[float, float]] = {p["id"]: (0.0, 0.0) for p in initial_players}
    player_team: Dict[str, str] = {}
    init_anchor: Dict[str, Dict[str, Any]] = {
        p["id"]: {"torso_sig": p.get("torso_sig"), "app_sig": p.get("app_sig")} for p in initial_players
    }
    used_init: set[int] = set()

    for p in initial_players:
        pid = p["id"]
        player_team[pid] = p["team"]
        if "click_px" in p and p["click_px"]:
            cpx, cpy = float(p["click_px"][0]), float(p["click_px"][1])
            best_idx = -1
            best_dist = float("inf")
            for d_idx, d in enumerate(first_dets):
                if d_idx in used_init or not d.get("foot_px"):
                    continue
                fx, fy = float(d["foot_px"][0]), float(d["foot_px"][1])
                d_px = math.hypot(cpx - fx, cpy - fy)
                if d.get("bbox_px"):
                    x1, y1, x2, y2 = d["bbox_px"]
                    if x1 <= cpx <= x2 and y1 <= cpy <= y2:
                        d_px *= 0.35
                if d_px < best_dist:
                    best_dist = d_px
                    best_idx = d_idx
            if best_idx >= 0 and best_dist < 280.0:
                used_init.add(best_idx)
                bd = first_dets[best_idx]
                last_px[pid] = (float(bd["foot_px"][0]), float(bd["foot_px"][1]))
                if bd.get("bbox_px"):
                    last_box[pid] = list(bd["bbox_px"])
                    last_bh[pid] = max(50.0, float(bd["bbox_px"][3] - bd["bbox_px"][1]))
                if best_dist < 110.0:
                    if bd.get("torso_sig") is not None:
                        init_anchor[pid]["torso_sig"] = list(bd["torso_sig"])
                    if bd.get("app_sig") is not None:
                        init_anchor[pid]["app_sig"] = bd["app_sig"]
            else:
                last_px[pid] = (cpx, cpy)

    pids = list(last_px.keys())
    team_s = {
        t: sum(play_axis.signed_pos(last_px[p][0], last_px[p][1]) for p in pids if player_team[p] == t)
        / max(1, sum(1 for p in pids if player_team[p] == t))
        for t in set(player_team.values())
    }
    split_s = sum(team_s.values()) / max(1, len(team_s)) if len(team_s) >= 2 else 0.0
    team_half: Dict[str, str] = {}
    if len(team_s) == 2:
        t_list = sorted(team_s.items(), key=lambda kv: kv[1])
        team_half[t_list[0][0]] = "far"
        team_half[t_list[1][0]] = "near"
    else:
        for t_k in team_s:
            team_half[t_k] = "near" if team_s[t_k] >= split_s else "far"

    def _half_px(fx: float, fy: float) -> str:
        return "near" if play_axis.signed_pos(fx, fy) >= split_s else "far"

    ever_seen = {pid: False for pid in pids}
    last_seen = {pid: 0 for pid in pids}
    step_unit = max(1, int(stride_frames))
    out: List[Dict[str, Dict[str, Any]]] = []
    switches = 0
    saw_empty = False

    def _commit_px(pid: str, det: Dict[str, Any], reset_kin: bool = False) -> None:
        nonlocal switches
        fx, fy = float(det["foot_px"][0]), float(det["foot_px"][1])
        gap_s = max(1, f_idx - last_seen[pid])
        px0, py0 = last_px[pid]
        if reset_kin:
            vel_px[pid] = (0.0, 0.0)
        elif ever_seen[pid] and gap_s <= 4:
            vx_n = (fx - px0) / gap_s
            vy_n = (fy - py0) / gap_s
            vel_px[pid] = (0.6 * vx_n + 0.4 * vel_px[pid][0], 0.6 * vy_n + 0.4 * vel_px[pid][1])
        else:
            vel_px[pid] = (0.0, 0.0)
        if not reset_kin and ever_seen[pid] and math.hypot(fx - px0, fy - py0) > last_bh[pid] * 1.8:
            switches += 1
        ever_seen[pid] = True
        last_seen[pid] = f_idx
        last_px[pid] = (fx, fy)
        if det.get("bbox_px"):
            last_box[pid] = list(det["bbox_px"])
            last_bh[pid] = max(50.0, float(det["bbox_px"][3] - det["bbox_px"][1]))
        if init_anchor[pid].get("torso_sig") is None and det.get("torso_sig") is not None:
            init_anchor[pid]["torso_sig"] = list(det["torso_sig"])
        if init_anchor[pid].get("app_sig") is None and det.get("app_sig") is not None:
            init_anchor[pid]["app_sig"] = det["app_sig"]
        f_map[pid] = det

    for f_idx, f_dets in enumerate(frames_dets):
        f_map: Dict[str, Dict[str, Any]] = {}
        used_d: set[int] = set()
        if not f_dets:
            saw_empty = True
            out.append(f_map)
            continue

        if saw_empty and len(team_half) == 2 and all(init_anchor[p].get("app_sig") or init_anchor[p].get("torso_sig") for p in pids):
            valid_f = [d for d in f_dets if d.get("foot_px")]
            if any(_half_px(float(d["foot_px"][0]), float(d["foot_px"][1])) == "near" for d in valid_f) and any(
                _half_px(float(d["foot_px"][0]), float(d["foot_px"][1])) == "far" for d in valid_f
            ):
                def _hyp_px(flipped: bool) -> float:
                    mat = np.full((len(pids), len(valid_f)), 1e3, dtype=np.float64)
                    for ri, p_id in enumerate(pids):
                        eh = team_half[player_team[p_id]]
                        if flipped:
                            eh = "far" if eh == "near" else "near"
                        for cj, dc in enumerate(valid_f):
                            if _half_px(float(dc["foot_px"][0]), float(dc["foot_px"][1])) == eh:
                                mat[ri, cj] = _sig_appearance_distance(init_anchor[p_id], dc)
                    rr, cc = linear_sum_assignment(mat)
                    cs = [float(mat[r, c]) for r, c in zip(rr, cc) if mat[r, c] < 100]
                    return sum(cs) / max(1, len(cs)) if len(cs) >= 2 else 1e3

                c0, c1 = _hyp_px(False), _hyp_px(True)
                if c1 + 0.08 < c0 and c1 < c0 * 0.80:
                    for tk in list(team_half.keys()):
                        team_half[tk] = "far" if team_half[tk] == "near" else "near"
        saw_empty = False

        n_p, n_d = len(pids), len(f_dets)
        cost = np.full((n_p, n_d + n_p), 1e6, dtype=np.float64)
        for ri in range(n_p):
            cost[ri, n_d + ri] = 50.0
        for ri, pid in enumerate(pids):
            px0, py0 = last_px[pid]
            gap_s = max(1, f_idx - last_seen[pid])
            gap = gap_s * step_unit
            vx, vy = vel_px[pid]
            damp = 0.85 ** min(gap_s, 6)
            pred_x = px0 + vx * min(gap_s, 5) * damp
            pred_y = py0 + vy * min(gap_s, 5) * damp
            bh_ref = max(60.0, last_bh[pid])
            if mv_motion_model is not None and ever_seen[pid] and gap >= 3:
                vel_ps = (vx * (30.0 / step_unit), vy * (30.0 / step_unit)) if (vx != 0.0 or vy != 0.0) else None
                nn_px, _sig = predict_next_px_pos(
                    mv_motion_model, (px0, py0), vel_ps, gap / 30.0, bh_ref, play_axis
                )
                w_nn = min(0.70, 0.25 * (gap_s - 1))
                pred_x = (1.0 - w_nn) * pred_x + w_nn * nn_px[0]
                pred_y = (1.0 - w_nn) * pred_y + w_nn * nn_px[1]

            exp_h = team_half.get(player_team[pid], "near")
            for cj, det in enumerate(f_dets):
                if not det.get("foot_px"):
                    continue
                fx, fy = float(det["foot_px"][0]), float(det["foot_px"][1])
                dist_pred = math.hypot(fx - pred_x, fy - pred_y)
                dist_raw = math.hypot(fx - px0, fy - py0)
                max_px = min(4.2 * bh_ref, bh_ref * (0.95 + 0.22 * gap))
                if min(dist_pred, dist_raw) > max_px:
                    continue
                app_d = _sig_appearance_distance(init_anchor[pid], det)
                det_h = _half_px(fx, fy)
                cross_pen = 0.0
                if det_h != exp_h and (dist_raw > 0.75 * bh_ref or gap_s > 3) and app_d >= 0.20:
                    cross_pen = 2.4
                iou_b = -0.8 * _bbox_iou(last_box[pid], det.get("bbox_px")) if (gap_s <= 3 and last_box[pid] and det.get("bbox_px")) else 0.0
                norm_d = dist_pred / bh_ref
                cost[ri, cj] = min(49.5, max(0.01, norm_d * 1.15 + app_d * 2.1 + iou_b + cross_pen))

        r_ind, c_ind = linear_sum_assignment(cost)
        for ri, cj in zip(r_ind, c_ind):
            if cj < n_d and cost[ri, cj] < 50.0:
                used_d.add(int(cj))
                _commit_px(pids[ri], f_dets[int(cj)])

        # Unstick recovery pass when an occluded player reappears on their assigned half
        recover_gap = max(2, int(round(6 / step_unit)))
        unmatched = [
            pid for pid in pids
            if pid not in f_map
            and (
                (not ever_seen[pid] and (f_idx - last_seen[pid] >= 1 or f_idx == 0))
                or (f_idx - last_seen[pid] >= recover_gap)
            )
        ]
        if unmatched:
            re_pairs: List[Tuple[float, str, int]] = []
            for pid in unmatched:
                px0, py0 = last_px[pid]
                bh_ref = max(60.0, last_bh[pid])
                exp_h = team_half.get(player_team[pid], "near")
                for cj, det in enumerate(f_dets):
                    if cj in used_d or not det.get("foot_px"):
                        continue
                    fx, fy = float(det["foot_px"][0]), float(det["foot_px"][1])
                    det_h = _half_px(fx, fy)
                    if det_h != exp_h and len(team_half) == 2:
                        continue
                    d_norm = math.hypot(fx - px0, fy - py0) / bh_ref
                    app_d = _sig_appearance_distance(init_anchor[pid], det) if ever_seen[pid] else 0.0
                    re_pairs.append((d_norm * 0.45 + app_d * 1.8, pid, cj))
            re_pairs.sort(key=lambda x: x[0])
            for _sc, pid, cj in re_pairs:
                if pid in f_map or cj in used_d:
                    continue
                used_d.add(cj)
                _commit_px(pid, f_dets[cj], reset_kin=True)

        out.append(f_map)
    return out, switches


def assign_and_stitch_tracks(
    frames_dets: List[List[Dict[str, Any]]],
    initial_players: List[Dict[str, Any]],
    H: Optional[np.ndarray],
    stride_frames: int = 1,
    *,
    anchor_index: Optional[int] = None,
    motion_model: Optional[Dict[str, Any]] = None,
    play_axis: Optional[Any] = None,
    mv_motion_model: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Dict[str, Any]]], int]:
    """Bind identities at the selected keyframe and track in both directions."""
    has_court_coords = H is not None and any(
        d.get("foot_court_m") is not None for fd in frames_dets for d in fd
    )
    if anchor_index is None:
        if has_court_coords:
            return _track_from_first_detection(frames_dets, initial_players, H, stride_frames, motion_model=motion_model)
        return _track_from_first_detection_px(
            frames_dets, initial_players, stride_frames, play_axis=play_axis, mv_motion_model=mv_motion_model
        )
    if not 0 <= anchor_index < len(frames_dets):
        raise ValueError("Khung gán VĐV nằm ngoài đoạn phân tích")

    if has_court_coords:
        forward, switches = _track_from_first_detection(
            frames_dets[anchor_index:], initial_players, H, stride_frames, exact_seed=True, motion_model=motion_model
        )
        if anchor_index == 0:
            return forward, switches
        backward, backward_switches = _track_from_first_detection(
            frames_dets[anchor_index::-1], initial_players, H, stride_frames, exact_seed=True, motion_model=motion_model
        )
        return backward[:0:-1] + forward, switches + backward_switches
    forward, switches = _track_from_first_detection_px(
        frames_dets[anchor_index:], initial_players, stride_frames, exact_seed=True,
        play_axis=play_axis, mv_motion_model=mv_motion_model,
    )
    if anchor_index == 0:
        return forward, switches
    backward, backward_switches = _track_from_first_detection_px(
        frames_dets[anchor_index::-1], initial_players, stride_frames, exact_seed=True,
        play_axis=play_axis, mv_motion_model=mv_motion_model,
    )
    return backward[:0:-1] + forward, switches + backward_switches


def _track_from_first_detection(
    frames_dets: List[List[Dict[str, Any]]],
    initial_players: List[Dict[str, Any]],
    H: np.ndarray,
    stride_frames: int,
    *,
    exact_seed: bool = False,
    motion_model: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Dict[str, Any]]], int]:
    """Assign player IDs optimally via Hungarian matching + damped velocity / PlayerMotionNet prior, IoU & HSV."""
    from scipy.optimize import linear_sum_assignment
    from ai_core.player_motion import predict_next_court_pos

    first_dets = frames_dets[0] if exact_seed else next((fd for fd in frames_dets if fd), [])
    last_court_pos: Dict[str, Tuple[float, float]] = {}
    player_team: Dict[str, str] = {}
    anchor_sig: Dict[str, Optional[List[float]]] = {p["id"]: p.get("torso_sig") for p in initial_players}
    init_anchor: Dict[str, Dict[str, Any]] = {
        p["id"]: {"torso_sig": p.get("torso_sig"), "app_sig": p.get("app_sig")} for p in initial_players
    }
    gallery_by_half: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    used_initial_dets: set[int] = set()

    for p in initial_players:
        pid = p["id"]
        player_team[pid] = p["team"]
        if "init_court_m" in p and p["init_court_m"] is not None:
            last_court_pos[pid] = (float(p["init_court_m"][0]), float(p["init_court_m"][1]))
        elif "click_px" in p and first_dets:
            cpx, cpy = p["click_px"]
            best_det = None
            best_idx = -1
            min_dist = float("inf")
            for d_idx, d in enumerate(first_dets):
                if d_idx in used_initial_dets:
                    continue
                if "bbox_px" in d and d["bbox_px"]:
                    x1, y1, x2, y2 = d["bbox_px"]
                    cx = (x1 + x2) * 0.5
                    cy = (y1 + y2) * 0.5
                    dist_px = math.hypot(cpx - cx, cpy - cy)
                    if x1 <= cpx <= x2 and y1 <= cpy <= y2:
                        dist_px *= 0.35
                elif "foot_px" in d:
                    fx, fy = d["foot_px"]
                    dist_px = math.hypot(cpx - fx, cpy - fy)
                else:
                    dist_px = float("inf")

                if dist_px < min_dist:
                    min_dist = dist_px
                    best_det = d
                    best_idx = d_idx
            if best_det is not None and min_dist < 320.0:
                used_initial_dets.add(best_idx)
                last_court_pos[pid] = tuple(best_det["foot_court_m"])
                if min_dist < 110.0:
                    if best_det.get("torso_sig") is not None:
                        anchor_sig[pid] = list(best_det["torso_sig"])
                        init_anchor[pid]["torso_sig"] = list(best_det["torso_sig"])
                    if best_det.get("app_sig") is not None:
                        init_anchor[pid]["app_sig"] = best_det["app_sig"]
            else:
                last_court_pos[pid] = px_to_court_m(H, float(cpx), float(cpy))
        elif "click_px" in p:
            cpx, cpy = p["click_px"]
            last_court_pos[pid] = px_to_court_m(H, float(cpx), float(cpy))

    # Track dynamic court-half ownership so side/end swaps stay locked to the same player
    team_half: Dict[str, str] = {}
    for team_name in set(player_team.values()):
        team_ys = [last_court_pos[pid][1] for pid, t in player_team.items() if t == team_name and pid in last_court_pos]
        mean_y = sum(team_ys) / len(team_ys) if team_ys else (10.0 if team_name == "A" else 3.0)
        team_half[team_name] = "near" if mean_y >= 6.7 else "far"
    if "A" in team_half and "B" in team_half and team_half["A"] == team_half["B"]:
        ay = sum(last_court_pos[pid][1] for pid, t in player_team.items() if t == "A" and pid in last_court_pos)
        by = sum(last_court_pos[pid][1] for pid, t in player_team.items() if t == "B" and pid in last_court_pos)
        if ay >= by:
            team_half["A"], team_half["B"] = "near", "far"
        else:
            team_half["A"], team_half["B"] = "far", "near"

    def _half_of_y(ym: float) -> str:
        return "near" if ym >= 6.7 else "far"

    def _det_app_dist(pid: str, det: Dict[str, Any], det_half: Optional[str] = None) -> float:
        anc = init_anchor.get(pid) or {}
        anc_d = _sig_appearance_distance(anc, det) if (anc.get("app_sig") or anc.get("torso_sig")) else None
        gal = gallery_by_half.get((pid, det_half), []) if det_half else []
        gal_d = min((_sig_appearance_distance(g, det) for g in gal), default=None)
        if gal_d is not None and anc_d is not None:
            return 0.65 * gal_d + 0.35 * anc_d
        if gal_d is not None:
            return gal_d
        if anc_d is not None:
            return anc_d
        return 0.0

    def _evaluate_hyp_cost(l_dets: List[Dict[str, Any]], flipped: bool) -> Optional[float]:
        if not l_dets or not pids_order:
            return None
        n_p_h = len(pids_order)
        n_d_h = len(l_dets)
        h_mat = np.full((n_p_h, n_d_h), 1e4, dtype=np.float64)
        for r_i, pid in enumerate(pids_order):
            exp_h = team_half.get(player_team.get(pid, "A"), "near")
            if flipped:
                exp_h = "far" if exp_h == "near" else "near"
            for c_j, d_cand in enumerate(l_dets):
                if _half_of_y(float(d_cand["foot_court_m"][1])) != exp_h:
                    continue
                h_mat[r_i, c_j] = _det_app_dist(pid, d_cand, exp_h)
        r_ind, c_ind = linear_sum_assignment(h_mat)
        costs = [float(h_mat[r_i, c_j]) for r_i, c_j in zip(r_ind, c_ind) if h_mat[r_i, c_j] < 1e3]
        if len(costs) < max(2, min(n_p_h, n_d_h)):
            return None
        return float(sum(costs) / len(costs))

    assigned_frames: List[Dict[str, Dict[str, Any]]] = []
    id_switches = 0
    step_unit = max(1, int(stride_frames))
    last_foot_px: Dict[str, Optional[Tuple[float, float]]] = {
        p["id"]: (float(p["click_px"][0]), float(p["click_px"][1])) if "click_px" in p and p["click_px"] else None
        for p in initial_players
    }
    last_bbox_px: Dict[str, Optional[List[float]]] = {p["id"]: None for p in initial_players}
    vel_m: Dict[str, Tuple[float, float]] = {p["id"]: (0.0, 0.0) for p in initial_players}
    last_seen_idx: Dict[str, int] = {p["id"]: 0 for p in initial_players}
    ever_seen: Dict[str, bool] = {p["id"]: False for p in initial_players}
    teammates_map: Dict[str, List[str]] = {
        p["id"]: [q["id"] for q in initial_players if q["id"] != p["id"] and q.get("team") == p.get("team")]
        for p in initial_players
    }
    pids_order = list(last_court_pos.keys())
    saw_empty_cut = False
    walk_swap_streak = 0

    for f_idx, f_dets in enumerate(frames_dets):
        frame_map: Dict[str, Dict[str, Any]] = {}
        used_dets = set()
        if not f_dets:
            saw_empty_cut = True
            walk_swap_streak = 0
            assigned_frames.append(frame_map)
            continue

        relocate_frame = False
        long_gap = any(ever_seen[pid] and (f_idx - last_seen_idx.get(pid, 0)) * step_unit >= 10 for pid in pids_order)
        has_both_halves = (
            any(float(d["foot_court_m"][1]) >= 6.7 for d in f_dets)
            and any(float(d["foot_court_m"][1]) < 6.7 for d in f_dets)
        )
        has_app = all(
            (init_anchor[pid].get("app_sig") is not None or init_anchor[pid].get("torso_sig") is not None)
            for pid in pids_order
        )
        if (saw_empty_cut or long_gap) and has_both_halves and has_app and len(set(player_team.values())) == 2:
            lookahead = [
                fd for fd in frames_dets[f_idx : min(len(frames_dets), f_idx + 8)]
                if fd and any(float(d["foot_court_m"][1]) >= 6.7 for d in fd)
                and any(float(d["foot_court_m"][1]) < 6.7 for d in fd)
            ][:4]
            h0_scores: List[float] = []
            h1_scores: List[float] = []
            for ld in lookahead:
                s0 = _evaluate_hyp_cost(ld, False)
                s1 = _evaluate_hyp_cost(ld, True)
                if s0 is not None and s1 is not None:
                    h0_scores.append(s0)
                    h1_scores.append(s1)
            if h0_scores and h1_scores:
                m0 = sum(h0_scores) / len(h0_scores)
                m1 = sum(h1_scores) / len(h1_scores)
                if m1 + 0.08 < m0 and m1 < m0 * 0.80:
                    for t_k in list(team_half.keys()):
                        team_half[t_k] = "far" if team_half[t_k] == "near" else "near"
                    relocate_frame = True
                    walk_swap_streak = 0
        saw_empty_cut = False

        def _commit_match(
            pid: str, d_idx: int, dist: float, count_switch: bool = True, reset_kin: bool = False
        ) -> None:
            nonlocal id_switches
            used_dets.add(d_idx)
            det = f_dets[d_idx]
            prev_m_c = last_court_pos[pid]
            new_m_c = (float(det["foot_court_m"][0]), float(det["foot_court_m"][1]))
            gap_raw = max(1, f_idx - last_seen_idx.get(pid, 0))
            if reset_kin:
                vel_m[pid] = (0.0, 0.0)
            elif count_switch and ever_seen.get(pid) and dist > 1.25:
                id_switches += 1
                vel_m[pid] = (0.0, 0.0)
            elif ever_seen.get(pid) and gap_raw <= 4:
                vx_n = (new_m_c[0] - prev_m_c[0]) / gap_raw
                vy_n = (new_m_c[1] - prev_m_c[1]) / gap_raw
                spd_n = math.hypot(vx_n, vy_n)
                max_v_step = 0.35 * step_unit
                if spd_n > max_v_step:
                    sc = max_v_step / spd_n
                    vx_n *= sc
                    vy_n *= sc
                ovx, ovy = vel_m.get(pid, (0.0, 0.0))
                vel_m[pid] = (0.60 * vx_n + 0.40 * ovx, 0.60 * vy_n + 0.40 * ovy)
            else:
                vel_m[pid] = (0.0, 0.0)

            ever_seen[pid] = True
            last_court_pos[pid] = new_m_c
            cur_fx, cur_fy = None, None
            if "foot_px" in det and det["foot_px"] is not None:
                cur_fx, cur_fy = float(det["foot_px"][0]), float(det["foot_px"][1])
                last_foot_px[pid] = (cur_fx, cur_fy)
            if "bbox_px" in det and det["bbox_px"] is not None:
                last_bbox_px[pid] = list(det["bbox_px"])
            if det.get("torso_sig") is not None and anchor_sig.get(pid) is None:
                anchor_sig[pid] = list(det["torso_sig"])
            if init_anchor[pid].get("torso_sig") is None and det.get("torso_sig") is not None:
                init_anchor[pid]["torso_sig"] = list(det["torso_sig"])
            if init_anchor[pid].get("app_sig") is None and det.get("app_sig") is not None:
                init_anchor[pid]["app_sig"] = det["app_sig"]

            # Append to pure half-specific appearance gallery only when isolated & high-conf
            is_isolated = cur_fx is not None and all(
                o_idx == d_idx
                or o_det.get("foot_px") is None
                or math.hypot(float(o_det["foot_px"][0]) - cur_fx, float(o_det["foot_px"][1]) - cur_fy) > 95.0
                for o_idx, o_det in enumerate(f_dets)
            )
            if (
                float(det.get("conf", 0.0)) >= 0.45
                and is_isolated
                and (det.get("app_sig") is not None or det.get("torso_sig") is not None)
                and (reset_kin or dist < 1.2 or gap_raw <= 3)
            ):
                dh = _half_of_y(new_m_c[1])
                gal = gallery_by_half.setdefault((pid, dh), [])
                gal.append({"torso_sig": det.get("torso_sig"), "app_sig": det.get("app_sig")})
                if len(gal) > 6:
                    gal.pop(0)
            last_seen_idx[pid] = f_idx
            frame_map[pid] = det

        if pids_order and f_dets:
            n_p = len(pids_order)
            n_d = len(f_dets)
            cost_mat = np.full((n_p, n_d + n_p), 1e6, dtype=np.float64)
            raw_dist_mat = np.zeros((n_p, n_d), dtype=np.float64)
            for r_i in range(n_p):
                cost_mat[r_i, n_d + r_i] = 50.0

            for r_i, pid in enumerate(pids_order):
                prev_m = last_court_pos[pid]
                gap_steps = max(1, f_idx - last_seen_idx.get(pid, 0))
                gap = gap_steps * step_unit
                dt_pred = min(gap_steps, 6)
                damp = 0.85 ** min(gap_steps, 8)
                vx, vy = vel_m.get(pid, (0.0, 0.0))
                dx_p, dy_p = vx * dt_pred * damp, vy * dt_pred * damp
                p_norm = math.hypot(dx_p, dy_p)
                if p_norm > 2.2:
                    dx_p *= 2.2 / p_norm
                    dy_p *= 2.2 / p_norm
                pred_m = (prev_m[0] + dx_p, prev_m[1] + dy_p)
                # Blend PlayerMotionNet tactical recovery prior across occlusion gaps >= 3 frames
                if (
                    motion_model is not None
                    and ever_seen.get(pid)
                    and gap >= 3
                    and not (5.9 <= prev_m[1] <= 7.5)
                ):
                    dt_sec = gap / 30.0
                    vel_mps = (vx * (30.0 / step_unit), vy * (30.0 / step_unit)) if (vx != 0.0 or vy != 0.0) else None
                    nn_pred, _sigma = predict_next_court_pos(motion_model, prev_m, vel_mps, dt_sec)
                    w_nn = min(0.75, 0.25 * (gap - 2))
                    pred_m = (
                        (1.0 - w_nn) * pred_m[0] + w_nn * nn_pred[0],
                        (1.0 - w_nn) * pred_m[1] + w_nn * nn_pred[1],
                    )

                prev_px = last_foot_px.get(pid)
                prev_box = last_bbox_px.get(pid)
                mates = teammates_map.get(pid, [])
                mate_anc = init_anchor.get(mates[0]) if mates else None
                my_anc = init_anchor.get(pid)
                pair_app_d = _sig_appearance_distance(my_anc, mate_anc) if (my_anc and mate_anc) else 0.0
                distinct_jerseys = pair_app_d >= 0.24
                exp_half = team_half.get(player_team.get(pid, "A"), "near")

                for c_j, det in enumerate(f_dets):
                    xm, ym = det["foot_court_m"]
                    det_half = _half_of_y(float(ym))
                    app_d = _det_app_dist(pid, det, det_half)
                    has_cand_sig = (det.get("app_sig") is not None or det.get("torso_sig") is not None) and (
                        my_anc is not None and (my_anc.get("app_sig") is not None or my_anc.get("torso_sig") is not None)
                    )
                    app_weight = 2.20 if distinct_jerseys else 0.55

                    dist_raw = math.hypot(xm - prev_m[0], ym - prev_m[1])
                    dist_pred = math.hypot(xm - pred_m[0], ym - pred_m[1])
                    raw_dist_mat[r_i, c_j] = dist_raw

                    if relocate_frame:
                        half_pen = 0.0 if det_half == exp_half else 4.5
                        score_cost = half_pen + app_d * 2.8 + (dist_raw * 0.05 if det_half == exp_half else 0.0)
                        cost_mat[r_i, c_j] = min(49.5, max(0.01, score_cost))
                        continue

                    jersey_confirmed = distinct_jerseys and has_cand_sig and app_d < 0.34
                    max_dist_m = min(
                        4.8 if jersey_confirmed else 3.0,
                        1.15 + (0.28 if jersey_confirmed else 0.20) * gap,
                    )
                    if min(dist_raw, dist_pred) > max_dist_m:
                        continue

                    # Allow smooth frame-by-frame walking across Y=6.7, but penalize non-walk cross-net jumps
                    cross_pen = 0.0
                    if det_half != exp_half:
                        if dist_raw > 1.05 or gap_steps > 5:
                            if not (has_cand_sig and app_d < 0.22):
                                cross_pen = 2.8

                    iou_bonus = 0.0
                    if gap_steps <= 3 and prev_box is not None and det.get("bbox_px"):
                        iou = _bbox_iou(prev_box, det["bbox_px"])
                        iou_bonus = -0.80 * iou

                    if prev_px is not None and "foot_px" in det and det["foot_px"] is not None:
                        d_px = math.hypot(det["foot_px"][0] - prev_px[0], det["foot_px"][1] - prev_px[1])
                        max_px = min(
                            420.0 if jersey_confirmed else 240.0,
                            95.0 + (32.0 if jersey_confirmed else 22.0) * gap,
                        )
                        if d_px > max_px:
                            continue
                        score_cost = (
                            dist_pred * 0.50 + (d_px / 120.0) * 0.20 + app_d * app_weight + iou_bonus + cross_pen
                        )
                    else:
                        score_cost = dist_pred * 0.65 + app_d * app_weight + iou_bonus + cross_pen
                    cost_mat[r_i, c_j] = min(49.5, max(0.01, score_cost))

            row_ind, col_ind = linear_sum_assignment(cost_mat)
            for r_i, c_j in zip(row_ind, col_ind):
                if c_j < n_d and cost_mat[r_i, c_j] < 50.0:
                    _commit_match(
                        pids_order[r_i], int(c_j), float(raw_dist_mat[r_i, c_j]),
                        count_switch=not relocate_frame, reset_kin=relocate_frame,
                    )

        # Unstick missing/badly-seeded players by re-binding to unmatched detections
        recover_gap = max(2, int(round(6 / step_unit)))
        unmatched_pids = [
            pid
            for pid in pids_order
            if pid not in frame_map
            and (
                (not ever_seen.get(pid) and (f_idx - last_seen_idx.get(pid, 0) >= 1 or f_idx == 0))
                or (f_idx - last_seen_idx.get(pid, 0) >= recover_gap)
            )
        ]
        if unmatched_pids:
            re_pairs: List[Tuple[float, float, str, int]] = []
            for pid in unmatched_pids:
                prev_m = last_court_pos[pid]
                exp_half = team_half.get(player_team.get(pid, "A"), "near")
                gap_eff = (f_idx - last_seen_idx.get(pid, 0)) * step_unit
                for d_idx, det in enumerate(f_dets):
                    if d_idx in used_dets:
                        continue
                    xm, ym = det["foot_court_m"]
                    det_half = _half_of_y(float(ym))
                    dist = math.hypot(xm - prev_m[0], ym - prev_m[1])
                    if ever_seen.get(pid) and gap_eff < 10 and dist > 6.5:
                        continue
                    app_d = _det_app_dist(pid, det, det_half) if ever_seen.get(pid) else 0.0
                    half_pen = 0.0 if (det_half == exp_half or app_d < 0.24) else 1.8
                    re_pairs.append((dist * 0.35 + app_d * 1.4 + half_pen, dist, pid, d_idx))
            re_pairs.sort(key=lambda x: x[0])
            best_detection: Dict[str, int] = {}
            best_player: Dict[int, str] = {}
            for _, _, pid, d_idx in re_pairs:
                best_detection.setdefault(pid, d_idx)
                best_player.setdefault(d_idx, pid)
            for _cost, dist, pid, d_idx in re_pairs:
                if pid in frame_map or d_idx in used_dets:
                    continue
                if ever_seen.get(pid) and (best_detection[pid] != d_idx or best_player[d_idx] != pid):
                    continue
                _commit_match(pid, d_idx, dist, count_switch=bool(ever_seen.get(pid) and dist <= 4.5), reset_kin=(dist > 4.5))

        # Update dynamic side ownership after continuous cross-net walking
        if "A" in team_half and "B" in team_half:
            a_ys = [float(frame_map[p]["foot_court_m"][1]) for p in frame_map if player_team.get(p) == "A"]
            b_ys = [float(frame_map[p]["foot_court_m"][1]) for p in frame_map if player_team.get(p) == "B"]
            if a_ys and b_ys:
                a_far, b_near = all(y < 6.1 for y in a_ys), all(y > 7.3 for y in b_ys)
                a_near, b_far = all(y > 7.3 for y in a_ys), all(y < 6.1 for y in b_ys)
                if (team_half["A"] == "near" and a_far and b_near) or (team_half["A"] == "far" and a_near and b_far):
                    walk_swap_streak += 1
                    if walk_swap_streak >= 8:
                        team_half["A"], team_half["B"] = team_half["B"], team_half["A"]
                        walk_swap_streak = 0
                else:
                    walk_swap_streak = 0

        assigned_frames.append(frame_map)

    return assigned_frames, id_switches


def track_players_in_video(
    video_path: pathlib.Path,
    calib_data: Dict[str, Any],
    debug_video_path: Optional[pathlib.Path] = None,
    detector_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
    weights_dir: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    court_meta = calibrate_court(calib_data["calib_points"], mode=calib_data.get("mode", "doubles"))
    H = np.array(court_meta["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
    dims_m = court_meta["dims_m"]
    expected_count = 4 if court_meta["mode"] == "doubles" else 2

    yolo_model = None if detector_fn is not None else require_yolo_pose_model(weights_dir)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if debug_video_path is not None:
        debug_video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(debug_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))

    raw_frames: List[List[Dict[str, Any]]] = []
    frames_out: List[Dict[str, Any]] = []
    full_count_frames = 0
    idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = detector_fn(frame) if detector_fn is not None else detect_players_yolo_frame(frame, yolo_model)
        filtered = filter_court_player_detections(dets, H, dims_m, vh, vw, mode=court_meta["mode"])

        if len(filtered) >= expected_count:
            full_count_frames += 1
        raw_frames.append(filtered)
        frames_out.append({"i": idx, "detections": filtered})

        if writer is not None:
            dbg = frame.copy()
            for fd in filtered:
                x1, y1, x2, y2 = [int(v) for v in fd["bbox_px"]]
                fx, fy = [int(v) for v in fd["foot_px"]]
                cv2.rectangle(dbg, (x1, y1), (x2, y2), (0, 255, 180), 2)
                cv2.circle(dbg, (fx, fy), 5, (0, 80, 255), -1)
            writer.write(dbg)
        idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    initial_players = calib_data.get("initial_players", [])
    if not initial_players and raw_frames:
        seed_dets = select_best_seed_frame_dets(raw_frames, mode=court_meta["mode"], dims_m=dims_m)
        initial_players = auto_init_players_from_detections(seed_dets, mode=court_meta["mode"], dims_m=dims_m)

    motion_model = None
    if detector_fn is None:
        from ai_core.player_motion import load_player_motion_model
        motion_model = load_player_motion_model(weights_dir=weights_dir)

    assigned_per_frame, id_switches = (
        assign_and_stitch_tracks(raw_frames, initial_players, H, motion_model=motion_model) if initial_players else ([], 0)
    )
    for f_idx, pmap in enumerate(assigned_per_frame):
        frames_out[f_idx]["players"] = pmap

    ratio = round(full_count_frames / max(1, idx), 4)
    return {
        "video": str(video_path),
        "mode": court_meta["mode"],
        "total_frames": idx,
        "coverage_4_players_ratio": ratio,
        "id_switches": id_switches,
        "initial_players": initial_players,
        "frames": frames_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Track players with YOLO-Pose + court polygon filter.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--calib", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--debug-video", default=None)
    parser.add_argument("--weights-dir", default=None)
    args = parser.parse_args()

    try:
        calib_data = json.loads(pathlib.Path(args.calib).read_text(encoding="utf-8"))
        dbg_path = pathlib.Path(args.debug_video) if args.debug_video else None
        wdir = pathlib.Path(args.weights_dir) if args.weights_dir else None
        result = track_players_in_video(pathlib.Path(args.video), calib_data, dbg_path, weights_dir=wdir)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Tracked {args.video}: coverage={result['coverage_4_players_ratio']*100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
