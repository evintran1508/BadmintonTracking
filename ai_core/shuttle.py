from __future__ import annotations
import argparse
import json
import math
import pathlib
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np
from ai_core.players import _ensure_torch_numpy_bridge

TRACKNET_WEIGHTS_FILENAME = "tracknetv3.pt"
TRACKNET_H = 288
TRACKNET_W = 512
_TRACKNET_CACHE: Dict[str, Any] = {}


def require_tracknet_weights(weights_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    """Verify TrackNetV3 weights exist; fail loudly when missing (Rule 9: no silent fallback)."""
    root = pathlib.Path(__file__).resolve().parent.parent
    wdir = weights_dir if weights_dir is not None else (root / "weights")
    weights_file = wdir / TRACKNET_WEIGHTS_FILENAME
    if not weights_file.exists():
        raise FileNotFoundError(f"Thiếu weights/{TRACKNET_WEIGHTS_FILENAME}, chạy make weights")
    return weights_file


def build_tracknetv3_model(in_dim: int = 27, out_dim: int = 8) -> Any:
    """Build TrackNetV3 (`seq_len=8`, `bg_mode='concat'`) shared by training and strict inference."""
    _ensure_torch_numpy_bridge()
    import torch
    import torch.nn as nn

    class Conv2DBlock(nn.Module):
        def __init__(self, c_in: int, c_out: int) -> None:
            super().__init__()
            self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(c_out)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.relu(self.bn(self.conv(x)))

    class Double2DConv(nn.Module):
        def __init__(self, c_in: int, c_out: int) -> None:
            super().__init__()
            self.conv_1 = Conv2DBlock(c_in, c_out)
            self.conv_2 = Conv2DBlock(c_out, c_out)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv_2(self.conv_1(x))

    class Triple2DConv(nn.Module):
        def __init__(self, c_in: int, c_out: int) -> None:
            super().__init__()
            self.conv_1 = Conv2DBlock(c_in, c_out)
            self.conv_2 = Conv2DBlock(c_out, c_out)
            self.conv_3 = Conv2DBlock(c_out, c_out)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv_3(self.conv_2(self.conv_1(x)))

    class TrackNetV3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_block_1 = Double2DConv(in_dim, 64)
            self.down_block_2 = Double2DConv(64, 128)
            self.down_block_3 = Triple2DConv(128, 256)
            self.bottleneck = Triple2DConv(256, 512)
            self.up_block_1 = Triple2DConv(768, 256)
            self.up_block_2 = Double2DConv(384, 128)
            self.up_block_3 = Double2DConv(192, 64)
            self.predictor = nn.Conv2d(64, out_dim, kernel_size=1)
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = self.down_block_1(x)
            x2 = self.down_block_2(self.pool(x1))
            x3 = self.down_block_3(self.pool(x2))
            xb = self.bottleneck(self.pool(x3))
            u1 = self.up_block_1(torch.cat([self.upsample(xb), x3], dim=1))
            u2 = self.up_block_2(torch.cat([self.upsample(u1), x2], dim=1))
            u3 = self.up_block_3(torch.cat([self.upsample(u2), x1], dim=1))
            return torch.sigmoid(self.predictor(u3))

    return TrackNetV3()


def load_tracknet_model(weights_dir: Optional[pathlib.Path] = None) -> Tuple[Any, str]:
    """Load real TrackNetV3 (`seq_len=8`, `bg_mode='concat'`) with `strict=True` checkpoint verification."""
    weights_file = require_tracknet_weights(weights_dir)
    key = str(weights_file.resolve())
    if key in _TRACKNET_CACHE:
        return _TRACKNET_CACHE[key]

    _ensure_torch_numpy_bridge()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        import os
        try:
            torch.set_num_threads(max(1, min(6, (os.cpu_count() or 4) // 2)))
        except Exception:
            pass
    ckpt = torch.load(key, map_location=device, weights_only=False)
    model = build_tracknetv3_model(in_dim=27, out_dim=8).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    _TRACKNET_CACHE[key] = (model, device)
    return model, device


def _extract_blob_candidates(
    hmap: np.ndarray,
    num_labels: int,
    labels: np.ndarray,
    stats: np.ndarray,
    centroids: np.ndarray,
    orig_w: int,
    orig_h: int,
    threshold: float,
    min_peak: float,
    min_area: int,
    max_area: int,
    guide_xy: Optional[Tuple[float, float]],
) -> List[Tuple[float, int, float, float]]:
    """Collect sub-pixel probability-weighted shuttle candidates with border false-positive gating."""
    candidates: List[Tuple[float, int, float, float]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        rx = int(stats[lbl, cv2.CC_STAT_LEFT])
        ry = int(stats[lbl, cv2.CC_STAT_TOP])
        rw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        rh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        sub_mask = labels[ry : ry + rh, rx : rx + rw] == lbl
        sub_hm = hmap[ry : ry + rh, rx : rx + rw]
        peak = float(np.max(np.where(sub_mask, sub_hm, 0.0)))
        if peak < min_peak:
            continue

        weights = np.where(sub_mask, np.maximum(0.0, sub_hm - threshold * 0.5), 0.0)
        w_sum = float(np.sum(weights))
        if w_sum > 1e-6:
            ys_g, xs_g = np.mgrid[ry : ry + rh, rx : rx + rw]
            cx = float(np.sum(weights * xs_g) / w_sum)
            cy = float(np.sum(weights * ys_g) / w_sum)
        else:
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])

        x_px = round(cx * orig_w / TRACKNET_W, 2)
        y_px = round(cy * orig_h / TRACKNET_H, 2)
        near_border = (y_px < 0.015 * orig_h) or (x_px < 0.01 * orig_w) or (x_px > 0.99 * orig_w)
        if near_border and peak < 0.62:
            if guide_xy is None or guide_xy[0] is None or math.hypot(x_px - guide_xy[0], y_px - guide_xy[1]) > 60.0:
                continue
        candidates.append((peak, area, x_px, y_px))
    return candidates


def _extract_heatmap_peak(
    hmap: np.ndarray,
    orig_w: int,
    orig_h: int,
    threshold: float = 0.35,
    prev_xy: Optional[Tuple[float, float]] = None,
    pred_xy: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    max_prob = float(np.max(hmap))
    has_pred = pred_xy is not None and pred_xy[0] is not None
    low_thr = 0.20
    if max_prob < (low_thr if has_pred else threshold):
        return {"x_px": None, "y_px": None, "visible": False, "conf": round(max_prob, 3)}

    guide_xy = pred_xy if has_pred else prev_xy
    candidates: List[Tuple[float, int, float, float]] = []
    num_labels = 0
    labels = None
    stats = None
    centroids = None
    if max_prob >= threshold:
        binary = (hmap >= threshold).astype(np.uint8) * 255
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
        if num_labels > 1:
            # Shuttlecock blob in 512x288 is compact (usually 2 to 75 pixels)
            candidates = _extract_blob_candidates(
                hmap, num_labels, labels, stats, centroids, orig_w, orig_h, threshold, threshold, 2, 75, guide_xy
            )
    if not candidates and has_pred:
        # Kinematic-guided hysteresis recovery for faint motion-blurred shuttlecocks near prediction
        low_bin = (hmap >= low_thr).astype(np.uint8) * 255
        nl2, lbl2, st2, ct2 = cv2.connectedComponentsWithStats(low_bin)
        if nl2 > 1:
            max_gate = 36.0 * (orig_w / 1024.0)
            low_cands = _extract_blob_candidates(
                hmap, nl2, lbl2, st2, ct2, orig_w, orig_h, low_thr, low_thr, 2, 65, pred_xy
            )
            candidates = [
                c for c in low_cands if math.hypot(c[2] - pred_xy[0], c[3] - pred_xy[1]) <= max_gate
            ]
    if not candidates and num_labels > 1 and labels is not None and stats is not None and centroids is not None:
        candidates = _extract_blob_candidates(
            hmap, num_labels, labels, stats, centroids, orig_w, orig_h, threshold, 0.55, 1, 600, guide_xy
        )
    if not candidates:
        return {"x_px": None, "y_px": None, "visible": False, "conf": round(max_prob, 3)}

    if guide_xy is not None and guide_xy[0] is not None:
        def score_cand(c: Tuple[float, int, float, float]) -> float:
            peak, _area, x, y = c
            dist = math.hypot(x - guide_xy[0], y - guide_xy[1])
            dist_penalty = min(0.45, (dist / 320.0) * 0.45)
            return peak - dist_penalty
        best = max(candidates, key=score_cand)
    else:
        best = max(candidates, key=lambda c: c[0])

    return {"x_px": best[2], "y_px": best[3], "visible": True, "conf": round(best[0], 3)}


class _ShuttleKinematicState:
    """Short-horizon constant-velocity shuttle predictor (tolerates up to 4 missed frames)."""

    def __init__(self) -> None:
        self.last_xy: Optional[Tuple[float, float]] = None
        self.vel_xy: Tuple[float, float] = (0.0, 0.0)
        self.missed: int = 0

    def predict(self) -> Optional[Tuple[float, float]]:
        if self.last_xy is None or self.missed >= 4:
            return None
        dt = float(self.missed + 1)
        damp = 0.85 ** self.missed
        return (
            self.last_xy[0] + self.vel_xy[0] * dt * damp,
            self.last_xy[1] + self.vel_xy[1] * dt * damp,
        )

    def update(self, det: Dict[str, Any]) -> None:
        if det.get("visible") and det.get("x_px") is not None:
            cur = (float(det["x_px"]), float(det["y_px"]))
            if self.last_xy is not None and self.missed <= 3:
                dt = float(self.missed + 1)
                nvx = (cur[0] - self.last_xy[0]) / dt
                nvy = (cur[1] - self.last_xy[1]) / dt
                if self.missed == 0:
                    self.vel_xy = (0.65 * nvx + 0.35 * self.vel_xy[0], 0.65 * nvy + 0.35 * self.vel_xy[1])
                else:
                    self.vel_xy = (nvx, nvy)
            else:
                self.vel_xy = (0.0, 0.0)
            self.last_xy = cur
            self.missed = 0
        else:
            self.missed += 1
            if self.missed >= 4:
                self.last_xy = None
                self.vel_xy = (0.0, 0.0)


def _run_tracknetv3_windows(
    model: Any,
    device: Any,
    is_cuda: bool,
    bg_chw: np.ndarray,
    frames_rgb_chunk: List[np.ndarray],
    start_idx: int,
    orig_w: int,
    orig_h: int,
    prev_xy: Optional[Tuple[float, float]] = None,
    carry_hmap: Optional[List[Tuple[np.ndarray, int]]] = None,
    is_final: bool = True,
    kin_state: Optional[_ShuttleKinematicState] = None,
    stride: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Tuple[float, float]], List[np.ndarray], List[Tuple[np.ndarray, int]]]:
    """Run batched TrackNetV3 (seq_len=8) with overlap averaging on GPU and non-overlapping windows on CPU."""
    import torch
    from ai_core.players import _ensure_torch_numpy_bridge

    n_buf = len(frames_rgb_chunk)
    if n_buf == 0:
        return [], prev_xy, [], []
    _ensure_torch_numpy_bridge()

    seq_len = 8
    eff_stride = stride if stride is not None else 6
    batch_inputs: List[np.ndarray] = []
    batch_meta: List[Tuple[int, int]] = []  # (buf_offset, valid_len_in_buf)

    off = 0
    while off + seq_len <= n_buf:
        win = frames_rgb_chunk[off : off + seq_len]
        chw_list = [bg_chw] + [(f.astype(np.float32) / 255.0).transpose(2, 0, 1) for f in win]
        batch_inputs.append(np.concatenate(chw_list, axis=0))
        batch_meta.append((off, seq_len))
        off += eff_stride

    last_covered = (batch_meta[-1][0] + batch_meta[-1][1]) if batch_meta else 0
    if is_final and last_covered < n_buf:
        tail_off = max(0, n_buf - seq_len)
        win = list(frames_rgb_chunk[tail_off:n_buf])
        valid_len = len(win)
        while len(win) < seq_len:
            win.append(win[-1])
        chw_list = [bg_chw] + [(f.astype(np.float32) / 255.0).transpose(2, 0, 1) for f in win]
        batch_inputs.append(np.concatenate(chw_list, axis=0))
        batch_meta.append((tail_off, valid_len))

    # Determine how many leading frames in frames_rgb_chunk are completely finished vs carried
    if is_final:
        emit_count = n_buf
    else:
        # 'off' is the start of the next incomplete window; carry frames_rgb_chunk[off:]
        emit_count = off

    sum_hmaps = [np.zeros((TRACKNET_H, TRACKNET_W), dtype=np.float32) for _ in range(n_buf)]
    counts = [0] * n_buf

    if carry_hmap:
        for ch_idx, (hm, cnt) in enumerate(carry_hmap):
            if ch_idx < n_buf:
                sum_hmaps[ch_idx] += hm
                counts[ch_idx] += cnt

    if batch_inputs:
        inp_np = np.stack(batch_inputs, axis=0)  # (B, 27, 288, 512)
        inp_t = torch.from_numpy(inp_np).to(device)
        with torch.no_grad():
            if is_cuda:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    preds_batch = model(inp_t).float().detach().cpu().numpy()
            else:
                preds_batch = model(inp_t).detach().cpu().numpy()

        for w_idx, (win_off, valid_len) in enumerate(batch_meta):
            preds_np = preds_batch[w_idx]
            for k in range(valid_len):
                b_i = win_off + k
                if b_i < n_buf:
                    sum_hmaps[b_i] += preds_np[k]
                    counts[b_i] += 1

    state = kin_state if kin_state is not None else _ShuttleKinematicState()
    if kin_state is None and prev_xy is not None:
        state.last_xy = prev_xy

    out_dets: List[Dict[str, Any]] = []
    for b_i in range(emit_count):
        hm_avg = sum_hmaps[b_i] / max(1, counts[b_i])
        pred_xy = state.predict()
        det = _extract_heatmap_peak(hm_avg, orig_w, orig_h, prev_xy=state.last_xy, pred_xy=pred_xy)
        det["i"] = start_idx + b_i
        state.update(det)
        out_dets.append(det)

    next_carry_rgb = frames_rgb_chunk[emit_count:] if emit_count < n_buf else []
    next_carry_hmap = (
        [(sum_hmaps[b_i], counts[b_i]) for b_i in range(emit_count, n_buf) if counts[b_i] > 0]
        if emit_count < n_buf
        else []
    )
    return out_dets, state.last_xy, next_carry_rgb, next_carry_hmap


def _run_tracknetv3_sequence(
    frames_rgb_resized: List[np.ndarray],
    orig_w: int,
    orig_h: int,
    weights_dir: Optional[pathlib.Path] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> List[Dict[str, Any]]:
    model, device = load_tracknet_model(weights_dir)
    n = len(frames_rgb_resized)
    if n == 0:
        return []

    sample_step = max(1, n // 32)
    sampled = np.stack(frames_rgb_resized[::sample_step], axis=0)
    bg_chw = (np.median(sampled, axis=0).astype(np.float32) / 255.0).transpose(2, 0, 1)

    is_cuda = str(device).startswith("cuda")
    batch_chunks = 8 if is_cuda else 4
    win_stride = 6
    step_span = win_stride * batch_chunks
    raw_out: List[Dict[str, Any]] = []
    carry_rgb: List[np.ndarray] = []
    carry_hmap: List[Tuple[np.ndarray, int]] = []
    kin_state = _ShuttleKinematicState()
    emit_start = 0

    for b_start in range(0, n, step_span):
        b_end = min(n, b_start + step_span)
        is_final = b_end >= n
        buf = carry_rgb + frames_rgb_resized[b_start:b_end]
        dets, _prev, carry_rgb, carry_hmap = _run_tracknetv3_windows(
            model,
            device,
            is_cuda,
            bg_chw,
            buf,
            emit_start,
            orig_w,
            orig_h,
            carry_hmap=carry_hmap,
            is_final=is_final,
            kin_state=kin_state,
        )
        raw_out.extend(dets)
        emit_start += len(dets)
        if progress_cb is not None:
            progress_cb(emit_start, n)
    return raw_out


def _clear_shuttle_pt(cleaned: List[Dict[str, Any]], idx: int) -> None:
    cleaned[idx] = {"i": cleaned[idx].get("i", idx), "x_px": None, "y_px": None, "visible": False, "conf": 0.0}


def clean_shuttle_trajectory(
    raw_frames: List[Dict[str, Any]],
    fps: float = 30.0,
    max_step_px: float = 140.0,
    max_gap_sec: float = 0.35,
    excluded_frames: Optional[set[int]] = None,
) -> List[Dict[str, Any]]:
    if excluded_frames:
        cleaned = []
        start = 0
        for index in sorted(excluded_frames):
            if not 0 <= index < len(raw_frames):
                continue
            cleaned.extend(clean_shuttle_trajectory(raw_frames[start:index], fps, max_step_px, max_gap_sec))
            cleaned.append({"i": index, "x_px": None, "y_px": None, "visible": False,
                            "conf": 0.0, "court_visible": False})
            start = index + 1
        cleaned.extend(clean_shuttle_trajectory(raw_frames[start:], fps, max_step_px, max_gap_sec))
        return cleaned
    cleaned = [dict(f) for f in raw_frames]
    n = len(cleaned)
    if n == 0:
        return cleaned

    # 1. Suppress stationary locks (dead shuttle on floor / bright shoe / net tape) on full clips
    if n > 90:
        min_static = max(12, int(round(0.50 * fps)))
        vis_all = [i for i, f in enumerate(cleaned) if f.get("visible") and f.get("x_px") is not None]
        s_run: List[int] = []

        def _flush_static(run: List[int]) -> None:
            if len(run) >= min_static:
                xs_r = [float(cleaned[j]["x_px"]) for j in run]
                ys_r = [float(cleaned[j]["y_px"]) for j in run]
                if (max(xs_r) - min(xs_r)) < 6.0 and (max(ys_r) - min(ys_r)) < 6.0:
                    for j in run:
                        _clear_shuttle_pt(cleaned, j)

        for v_i in vis_all:
            if not s_run:
                s_run = [v_i]
            else:
                prev_i = s_run[-1]
                d_s = math.hypot(
                    float(cleaned[v_i]["x_px"]) - float(cleaned[prev_i]["x_px"]),
                    float(cleaned[v_i]["y_px"]) - float(cleaned[prev_i]["y_px"]),
                )
                if v_i - prev_i <= 2 and d_s <= 10.0:
                    s_run.append(v_i)
                else:
                    _flush_static(s_run)
                    s_run = [v_i]
        _flush_static(s_run)

    # 2. Drop 1-frame spikes bounded closely by coherent neighbors
    for i in range(1, n - 1):
        cur = cleaned[i]
        prev_f = cleaned[i - 1]
        next_f = cleaned[i + 1]
        if cur["visible"] and prev_f["visible"] and next_f["visible"]:
            d_prev = math.hypot(cur["x_px"] - prev_f["x_px"], cur["y_px"] - prev_f["y_px"])
            d_next = math.hypot(next_f["x_px"] - cur["x_px"], next_f["y_px"] - cur["y_px"])
            d_bridge = math.hypot(next_f["x_px"] - prev_f["x_px"], next_f["y_px"] - prev_f["y_px"])
            if d_prev > max_step_px and d_next > max_step_px and d_bridge <= max_step_px * 1.5:
                _clear_shuttle_pt(cleaned, i)

    # 3. Drop isolated 1-2 frame teleport blips on real clips
    if n > 90:
        vis_idx = [i for i, f in enumerate(cleaned) if f.get("visible") and f.get("x_px") is not None]
        bursts: List[List[int]] = []
        for vi in vis_idx:
            if not bursts:
                bursts.append([vi])
            else:
                pi = bursts[-1][-1]
                step_b = math.hypot(
                    float(cleaned[vi]["x_px"]) - float(cleaned[pi]["x_px"]),
                    float(cleaned[vi]["y_px"]) - float(cleaned[pi]["y_px"]),
                )
                if vi - pi <= 2 and step_b <= max_step_px * 1.4:
                    bursts[-1].append(vi)
                else:
                    bursts.append([vi])

        drop_frames: List[int] = []
        for bi, burst in enumerate(bursts):
            if len(burst) > 2:
                continue
            b_start, b_end = burst[0], burst[-1]
            sx, sy = float(cleaned[b_start]["x_px"]), float(cleaned[b_start]["y_px"])
            ex, ey = float(cleaned[b_end]["x_px"]), float(cleaned[b_end]["y_px"])
            prev_gap = (b_start - bursts[bi - 1][-1]) if bi > 0 else 999
            next_gap = (bursts[bi + 1][0] - b_end) if bi + 1 < len(bursts) else 999
            isolated_both = prev_gap > 10 and next_gap > 10
            teleport_prev = False
            if bi > 0 and prev_gap <= 10:
                pi = bursts[bi - 1][-1]
                dp = math.hypot(sx - float(cleaned[pi]["x_px"]), sy - float(cleaned[pi]["y_px"]))
                teleport_prev = dp > max_step_px * min(prev_gap, 3) * 0.95
            teleport_next = False
            if bi + 1 < len(bursts) and next_gap <= 10:
                ni = bursts[bi + 1][0]
                dn = math.hypot(float(cleaned[ni]["x_px"]) - ex, float(cleaned[ni]["y_px"]) - ey)
                teleport_next = dn > max_step_px * min(next_gap, 3) * 0.95
            if isolated_both or teleport_prev or teleport_next:
                drop_frames.extend(burst)

        for fi in drop_frames:
            _clear_shuttle_pt(cleaned, fi)

    # 4. Velocity-aware Hermite / linear gap interpolation with cross-gap teleport guard
    max_gap_frames = int(round(max_gap_sec * fps))
    vis_indices = [idx for idx, f in enumerate(cleaned) if f["visible"] and f["x_px"] is not None]
    for k in range(len(vis_indices) - 1):
        a = vis_indices[k]
        b = vis_indices[k + 1]
        gap = b - a - 1
        if 1 <= gap <= max_gap_frames:
            xa, ya = float(cleaned[a]["x_px"]), float(cleaned[a]["y_px"])
            xb, yb = float(cleaned[b]["x_px"]), float(cleaned[b]["y_px"])
            dist_ab = math.hypot(xb - xa, yb - ya)
            if dist_ab > max_step_px * 0.85 * (gap + 1):
                continue

            pts_interp: Optional[List[Tuple[float, float]]] = None
            has_va = a > 0 and cleaned[a - 1]["visible"] and cleaned[a - 1]["x_px"] is not None
            has_vb = b + 1 < n and cleaned[b + 1]["visible"] and cleaned[b + 1]["x_px"] is not None
            if gap >= 2 and has_va and has_vb:
                vax = xa - float(cleaned[a - 1]["x_px"])
                vay = ya - float(cleaned[a - 1]["y_px"])
                vbx = float(cleaned[b + 1]["x_px"]) - xb
                vby = float(cleaned[b + 1]["y_px"]) - yb
                if vax * vbx + vay * vby > 0:
                    span = float(b - a)
                    m0x, m0y = vax * span, vay * span
                    m1x, m1y = vbx * span, vby * span
                    cand_pts: List[Tuple[float, float]] = []
                    prev_hx, prev_hy = xa, ya
                    valid_hermite = True
                    for m in range(a + 1, b):
                        t = (m - a) / span
                        t2, t3 = t * t, t * t * t
                        h00 = 2 * t3 - 3 * t2 + 1
                        h10 = t3 - 2 * t2 + t
                        h01 = -2 * t3 + 3 * t2
                        h11 = t3 - t2
                        hx = h00 * xa + h10 * m0x + h01 * xb + h11 * m1x
                        hy = h00 * ya + h10 * m0y + h01 * yb + h11 * m1y
                        if math.hypot(hx - prev_hx, hy - prev_hy) > max_step_px:
                            valid_hermite = False
                            break
                        cand_pts.append((round(hx, 2), round(hy, 2)))
                        prev_hx, prev_hy = hx, hy
                    if valid_hermite and math.hypot(xb - prev_hx, yb - prev_hy) <= max_step_px:
                        pts_interp = cand_pts

            if pts_interp is None and 1 <= gap <= 5:
                # Damped one-sided quadratic bridge (linear x, gravity-capped y) when Hermite lacks both tangents
                fit_pts: Optional[List[Tuple[float, float, float]]] = None
                if (
                    a >= 2
                    and cleaned[a - 1]["visible"] and not cleaned[a - 1].get("interpolated")
                    and cleaned[a - 2]["visible"] and not cleaned[a - 2].get("interpolated")
                ):
                    fit_pts = [
                        (float(a - 2), float(cleaned[a - 2]["x_px"]), float(cleaned[a - 2]["y_px"])),
                        (float(a - 1), float(cleaned[a - 1]["x_px"]), float(cleaned[a - 1]["y_px"])),
                        (float(a), xa, ya),
                    ]
                elif (
                    b + 2 < n
                    and cleaned[b + 1]["visible"] and not cleaned[b + 1].get("interpolated")
                    and cleaned[b + 2]["visible"] and not cleaned[b + 2].get("interpolated")
                ):
                    fit_pts = [
                        (float(b), xb, yb),
                        (float(b + 1), float(cleaned[b + 1]["x_px"]), float(cleaned[b + 1]["y_px"])),
                        (float(b + 2), float(cleaned[b + 2]["x_px"]), float(cleaned[b + 2]["y_px"])),
                    ]
                if fit_pts is not None:
                    # Fit downward gravity accel from 3 consecutive points, damped and clamped
                    y0, y1, y2 = fit_pts[0][2], fit_pts[1][2], fit_pts[2][2]
                    acc_y = max(-2.5, min(6.5, (y2 - 2.0 * y1 + y0))) * 0.45
                    span = float(b - a)
                    cand_q: List[Tuple[float, float]] = []
                    prev_qx, prev_qy = xa, ya
                    ok_q = True
                    for m in range(a + 1, b):
                        t = (m - a) / span
                        qx = xa * (1.0 - t) + xb * t
                        qy = (ya * (1.0 - t) + yb * t) - 0.5 * acc_y * (m - a) * (b - m)
                        if math.hypot(qx - prev_qx, qy - prev_qy) > max_step_px:
                            ok_q = False
                            break
                        cand_q.append((round(qx, 2), round(qy, 2)))
                        prev_qx, prev_qy = qx, qy
                    if ok_q and math.hypot(xb - prev_qx, yb - prev_qy) <= max_step_px:
                        pts_interp = cand_q

            if pts_interp is None:
                pts_interp = [
                    (
                        round(xa * (1.0 - (m - a) / (b - a)) + xb * ((m - a) / (b - a)), 2),
                        round(ya * (1.0 - (m - a) / (b - a)) + yb * ((m - a) / (b - a)), 2),
                    )
                    for m in range(a + 1, b)
                ]

            for offset_m, m in enumerate(range(a + 1, b)):
                cleaned[m] = {
                    "i": cleaned[m].get("i", m),
                    "x_px": pts_interp[offset_m][0],
                    "y_px": pts_interp[offset_m][1],
                    "visible": True,
                    "conf": 0.55,
                    "interpolated": True,
                }

    # 5. Light directional smoothing + strict adjacent-step safety guard
    for i in range(1, n - 1):
        if (
            cleaned[i]["visible"]
            and cleaned[i - 1]["visible"]
            and cleaned[i + 1]["visible"]
            and not cleaned[i].get("interpolated")
            and not cleaned[i - 1].get("interpolated")
            and not cleaned[i + 1].get("interpolated")
        ):
            px, py = cleaned[i - 1]["x_px"], cleaned[i - 1]["y_px"]
            cx, cy = cleaned[i]["x_px"], cleaned[i]["y_px"]
            nx, ny = cleaned[i + 1]["x_px"], cleaned[i + 1]["y_px"]
            v1x, v1y = cx - px, cy - py
            v2x, v2y = nx - cx, ny - cy
            m1, m2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if m1 > 1e-6 and m2 > 1e-6:
                cos_a = (v1x * v2x + v1y * v2y) / (m1 * m2)
                if cos_a >= 0.85:
                    cleaned[i]["x_px"] = round(0.18 * px + 0.64 * cx + 0.18 * nx, 2)
                    cleaned[i]["y_px"] = round(0.18 * py + 0.64 * cy + 0.18 * ny, 2)

    for i in range(1, n):
        if cleaned[i]["visible"] and cleaned[i - 1]["visible"]:
            px, py = cleaned[i - 1]["x_px"], cleaned[i - 1]["y_px"]
            cx, cy = cleaned[i]["x_px"], cleaned[i]["y_px"]
            if math.hypot(cx - px, cy - py) > max_step_px:
                _clear_shuttle_pt(cleaned, i)

    return cleaned


def track_shuttle_in_video(
    video_path: pathlib.Path,
    labels_data: Optional[Dict[str, Any]] = None,
    debug_video_path: Optional[pathlib.Path] = None,
    detector_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    weights_dir: Optional[pathlib.Path] = None,
    max_frames: Optional[int] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    start_frame: int = 0,
    excluded_frames: Optional[set[int]] = None,
    precomputed_bg_samples: Optional[List[Tuple[int, np.ndarray]]] = None,
) -> Dict[str, Any]:
    if detector_fn is None:
        require_tracknet_weights(weights_dir)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    raw_frames: List[Dict[str, Any]] = []
    frames_bgr: List[np.ndarray] = []
    prev_bgr: Optional[np.ndarray] = None
    idx = 0
    excluded = excluded_frames or set()

    safe_start = max(0, int(start_frame or 0))
    limit_frames = max_frames if (max_frames is not None and max_frames > 0) else float("inf")
    avail = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 300) - safe_start)
    target_shuttle_n = min(int(limit_frames), avail) if limit_frames != float("inf") else avail
    target_shuttle_n = max(1, target_shuttle_n)

    if detector_fn is not None:
        while idx < limit_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in excluded:
                raw_frames.append({"i": idx, "visible": False, "x_px": None, "y_px": None, "conf": 0.0})
                prev_bgr = None
                if debug_video_path is not None:
                    frames_bgr.append(frame)
                idx += 1
                continue
            det = detector_fn(frame, prev_bgr)
            det["i"] = idx
            raw_frames.append(det)
            prev_bgr = frame
            if debug_video_path is not None:
                frames_bgr.append(frame)
            idx += 1
        cap.release()
    else:
        model, device = load_tracknet_model(weights_dir)
        is_cuda = str(device).startswith("cuda")

        # Estimate clean static median background per visible segment (prevents cut/lighting ghosting)
        visible_indices = [i for i in range(target_shuttle_n) if i not in excluded]
        if not visible_indices and target_shuttle_n:
            cap.release()
            return {"fps": fps, "frames": clean_shuttle_trajectory(
                [{} for _ in range(target_shuttle_n)], excluded_frames=excluded
            ), "recall_15px": 0.0, "total_frames": target_shuttle_n}

        vis_segs: List[List[int]] = [[visible_indices[0]]]
        for vi in visible_indices[1:]:
            if vi == vis_segs[-1][-1] + 1:
                vis_segs[-1].append(vi)
            else:
                vis_segs.append([vi])
        if len(vis_segs) > 8:
            vis_segs = [visible_indices]

        seg_bg_list: List[Tuple[int, int, np.ndarray]] = []
        valid_pre_bg = [
            (s_idx, rgb_arr)
            for s_idx, rgb_arr in (precomputed_bg_samples or [])
            if s_idx not in excluded and rgb_arr is not None and rgb_arr.shape[:2] == (TRACKNET_H, TRACKNET_W)
        ]
        if valid_pre_bg:
            for seg_idx_list in vis_segs:
                s_lo, s_hi = seg_idx_list[0], seg_idx_list[-1]
                in_seg = [arr for s_i, arr in valid_pre_bg if s_lo <= s_i <= s_hi]
                if not in_seg:
                    in_seg = [arr for _s_i, arr in valid_pre_bg]
                seg_bg = (np.median(np.stack(in_seg, axis=0), axis=0).astype(np.float32) / 255.0).transpose(2, 0, 1)
                seg_bg_list.append((s_lo, s_hi, seg_bg))
        else:
            per_seg_samples = max(8, min(32, 48 // max(1, len(vis_segs))))
            for seg_idx_list in vis_segs:
                sample_count = min(per_seg_samples, len(seg_idx_list))
                sample_positions = list(
                    dict.fromkeys(
                        safe_start + seg_idx_list[int(x)]
                        for x in np.linspace(0, len(seg_idx_list) - 1, num=sample_count)
                    )
                )
                bg_samples: List[np.ndarray] = []
                for s_pos in sample_positions:
                    if s_pos > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, s_pos)
                    ok_s, fr_s = cap.read()
                    if ok_s and fr_s is not None:
                        rgb_s = cv2.cvtColor(fr_s, cv2.COLOR_BGR2RGB)
                        bg_samples.append(cv2.resize(rgb_s, (TRACKNET_W, TRACKNET_H), interpolation=cv2.INTER_AREA))
                if bg_samples:
                    seg_bg = (np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.float32) / 255.0).transpose(2, 0, 1)
                    bg_samples.clear()
                    seg_bg_list.append((seg_idx_list[0], seg_idx_list[-1], seg_bg))
        cap.release()
        if not seg_bg_list:
            raise ValueError(f"Video contains 0 readable frames for shuttle tracking: {video_path}")
        bg_chw = seg_bg_list[0][2]

        def _bg_for_frame(f_i: int) -> np.ndarray:
            for s_lo, s_hi, s_bg in seg_bg_list:
                if s_lo <= f_i <= s_hi:
                    return s_bg
            return bg_chw

        # Re-open sequentially from safe_start to stream overlapping 6-stride chunks with bounded RAM
        cap = cv2.VideoCapture(str(video_path))
        if safe_start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, safe_start)

        win_stride = 6 if is_cuda else 7
        step_span = win_stride * (8 if is_cuda else 4)
        shuttle_step = 1 if (is_cuda or fps <= 36.0) else 2
        chunk_rgb: List[np.ndarray] = []
        carry_rgb: List[np.ndarray] = []
        carry_hmap: List[Tuple[np.ndarray, int]] = []
        pending_indices: List[int] = []
        raw_by_idx: Dict[int, Dict[str, Any]] = {}
        kin_state = _ShuttleKinematicState()
        emit_start = 0

        def flush_window(is_final: bool) -> None:
            nonlocal emit_start, carry_rgb, carry_hmap, pending_indices
            if not (carry_rgb or chunk_rgb):
                return
            buf = carry_rgb + chunk_rgb
            chunk_rgb.clear()
            active_bg = _bg_for_frame(pending_indices[0] if pending_indices else emit_start)
            dets, _prev, carry_rgb, carry_hmap = _run_tracknetv3_windows(
                model, device, is_cuda, active_bg, buf, emit_start, vw, vh,
                carry_hmap=carry_hmap, is_final=is_final, kin_state=kin_state, stride=win_stride,
            )
            for d in dets:
                orig_i = pending_indices.pop(0) if pending_indices else emit_start
                d["i"] = orig_i
                raw_by_idx[orig_i] = d
            emit_start += len(dets)

        while idx < limit_frames:
            if idx in excluded:
                ok, frame = cap.read()
                if not ok:
                    break
                flush_window(is_final=True)
                carry_rgb, carry_hmap = [], []
                pending_indices.clear()
                kin_state = _ShuttleKinematicState()
                raw_by_idx[idx] = {"i": idx, "visible": False, "x_px": None, "y_px": None, "conf": 0.0}
                if debug_video_path is not None:
                    frames_bgr.append(frame)
                idx += 1
                emit_start = idx
                continue

            should_sample = (shuttle_step == 1) or (idx % shuttle_step == 0) or (idx == target_shuttle_n - 1)
            if not should_sample and debug_video_path is None:
                ok = cap.grab()
                if not ok:
                    break
                idx += 1
                continue

            ok, frame = cap.read()
            if not ok:
                break
            if debug_video_path is not None:
                frames_bgr.append(frame)
            if should_sample:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                chunk_rgb.append(cv2.resize(rgb, (TRACKNET_W, TRACKNET_H), interpolation=cv2.INTER_AREA))
                pending_indices.append(idx)
            idx += 1
            if len(chunk_rgb) >= step_span:
                flush_window(is_final=False)
                if progress_cb is not None:
                    progress_cb(idx, target_shuttle_n)
                else:
                    print(f"STATUS:Đang theo dõi đường cầu: khung {idx}/{target_shuttle_n}...", flush=True)
        cap.release()

        flush_window(is_final=True)
        raw_frames = [
            raw_by_idx.get(i, {"i": i, "visible": False, "x_px": None, "y_px": None, "conf": 0.0})
            for i in range(idx)
        ]
        if progress_cb is not None:
            progress_cb(idx, target_shuttle_n)

    diag_px = math.hypot(vw, vh)
    max_step = max(58.0, min(145.0, diag_px * 0.085 * (30.0 / max(15.0, fps))))
    cleaned = clean_shuttle_trajectory(raw_frames, fps=fps, max_step_px=max_step, excluded_frames=excluded_frames)

    if debug_video_path is not None:
        debug_video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(debug_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))
        for i, dbg in enumerate(frames_bgr):
            out = dbg.copy()
            sf = cleaned[i]
            if sf["visible"] and sf["x_px"] is not None:
                sx, sy = int(round(sf["x_px"])), int(round(sf["y_px"]))
                cv2.circle(out, (sx, sy), 9, (0, 230, 255), 2)
            writer.write(out)
        writer.release()

    recall_15px = 0.0
    if labels_data and "gt_shuttle_px" in labels_data:
        gt_vis = [g for g in labels_data["gt_shuttle_px"] if g.get("visible") and g.get("x_px") is not None]
        hits = 0
        for g in gt_vis:
            f_i = g["frame"]
            if f_i < len(cleaned) and cleaned[f_i]["visible"] and cleaned[f_i]["x_px"] is not None:
                err = math.hypot(cleaned[f_i]["x_px"] - g["x_px"], cleaned[f_i]["y_px"] - g["y_px"])
                if err <= 15.0:
                    hits += 1
        recall_15px = round(hits / max(1, len(gt_vis)), 4)

    return {
        "video": str(video_path),
        "fps": fps,
        "total_frames": len(cleaned),
        "recall_15px": recall_15px,
        "frames": cleaned,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Track shuttlecock with TrackNetV3 and clean trajectory.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--labels", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--debug-video", default=None)
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    try:
        lbl = json.loads(pathlib.Path(args.labels).read_text(encoding="utf-8")) if args.labels else None
        dbg = pathlib.Path(args.debug_video) if args.debug_video else None
        wdir = pathlib.Path(args.weights_dir) if args.weights_dir else None
        res = track_shuttle_in_video(
            pathlib.Path(args.video), lbl, dbg, weights_dir=wdir, max_frames=args.max_frames
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Shuttle tracked {args.video}: recall_15px={res['recall_15px']*100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
