"""Orientation-agnostic court homography used ONLY to measure real meters.

The classic rear-view detector in court.py assumes the far baseline is a roughly
horizontal line. Club cameras often sit beside the net or at a corner, so here we
fit four painted BWF lines (two of each family) from any orientation and keep a
hypothesis only when many of the 12 painted court lines land on white paint.
If no hypothesis is trusted we return None (AGENTS.md rule 9: never fake meters).
"""
from __future__ import annotations

import itertools
import math
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ai_core.court import _cluster_lines_by_intercept, _extract_court_mat_masks, _intersect_abc, _line_abc

COURT_W_M = 6.1
COURT_L_M = 13.4
_SAMPLES = 16

# (x1, y1, x2, y2, family): family "x" = X is constant (sideline), "y" = Y is constant
_BWF_LINES: Tuple[Tuple[float, float, float, float, str], ...] = (
    (0.0, 0.0, COURT_W_M, 0.0, "y"),
    (0.0, COURT_L_M, COURT_W_M, COURT_L_M, "y"),
    (0.0, 4.72, COURT_W_M, 4.72, "y"),
    (0.0, 8.68, COURT_W_M, 8.68, "y"),
    (0.0, 0.76, COURT_W_M, 0.76, "y"),
    (0.0, 12.64, COURT_W_M, 12.64, "y"),
    (0.0, 0.0, 0.0, COURT_L_M, "x"),
    (COURT_W_M, 0.0, COURT_W_M, COURT_L_M, "x"),
    (0.46, 0.0, 0.46, COURT_L_M, "x"),
    (COURT_W_M - 0.46, 0.0, COURT_W_M - 0.46, COURT_L_M, "x"),
    (COURT_W_M / 2, 0.0, COURT_W_M / 2, 4.72, "x"),
    (COURT_W_M / 2, 8.68, COURT_W_M / 2, COURT_L_M, "x"),
)

_X_ROLES = ((0.0, 6.1), (0.46, 5.64), (0.0, 5.64), (0.46, 6.1))
_Y_ROLES = ((0.0, 13.4), (4.72, 8.68), (0.76, 12.64), (0.0, 8.68), (4.72, 13.4), (0.76, 8.68), (4.72, 12.64), (0.0, 4.72), (8.68, 13.4))


def _build_samples() -> Tuple[np.ndarray, np.ndarray]:
    ts = np.linspace(0.05, 0.95, _SAMPLES)
    pts = np.zeros((len(_BWF_LINES), _SAMPLES, 3), dtype=np.float64)
    fam = np.zeros(len(_BWF_LINES), dtype=np.int32)
    for i, (x1, y1, x2, y2, f) in enumerate(_BWF_LINES):
        pts[i, :, 0] = x1 + ts * (x2 - x1)
        pts[i, :, 1] = y1 + ts * (y2 - y1)
        pts[i, :, 2] = 1.0
        fam[i] = 0 if f == "x" else 1
    return pts, fam


_SAMPLE_PTS, _SAMPLE_FAM = _build_samples()


def _prepare_frame(frame: np.ndarray) -> Optional[Dict[str, Any]]:
    vh, vw = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray[::8, ::8])) < 14.0:
        return None
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    mat_mask, clean_mat = _extract_court_mat_masks(frame)
    if mat_mask is None or clean_mat is None:
        return None
    wmask = ((gray > 142) & (tophat > 12)).astype(np.uint8) * 255
    wmask[: int(vh * 0.25), :] = 0
    wmask = cv2.bitwise_and(wmask, mat_mask)
    near = cv2.dilate((wmask > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    return {"vw": vw, "vh": vh, "wmask": wmask, "near": near, "clean_mat": clean_mat}


def score_homography(H_inv: np.ndarray, prep: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """Return (score, details). score < 0 means rejected."""
    vw, vh = prep["vw"], prep["vh"]
    near, mat = prep["near"], prep["clean_mat"]
    proj = _SAMPLE_PTS @ H_inv.T  # (L, S, 3)
    w = proj[:, :, 2]
    ok_w = np.abs(w) > 1e-6
    w_safe = np.where(ok_w, w, 1.0)
    px = np.rint(proj[:, :, 0] / w_safe).astype(np.int64)
    py = np.rint(proj[:, :, 1] / w_safe).astype(np.int64)
    inside = ok_w & (px >= 0) & (px < vw) & (py >= 0) & (py < vh)
    pxc = np.clip(px, 0, vw - 1)
    pyc = np.clip(py, 0, vh - 1)
    hit = inside & (near[pyc, pxc] > 0)
    valid_n = inside.sum(axis=1)
    hit_n = hit.sum(axis=1)
    used = valid_n >= 5
    if int(used.sum()) < 7 or int(valid_n[used].sum()) < 70:
        return -1.0, {}
    rates = np.where(used, hit_n / np.maximum(1, valid_n), 0.0)
    matched = used & (rates >= 0.5)
    mean_rate = float(hit_n[used].sum() / max(1, valid_n[used].sum()))
    n_x = int((matched & (_SAMPLE_FAM == 0)).sum())
    n_y = int((matched & (_SAMPLE_FAM == 1)).sum())
    if mean_rate < 0.62 or n_x < 3 or n_y < 3:
        return -1.0, {}

    # Interior grid must sit on the painted mat (rejects grids floating over walls)
    gx = np.linspace(0.6, COURT_W_M - 0.6, 5)
    gy = np.linspace(0.8, COURT_L_M - 0.8, 7)
    g = np.array([[x, y, 1.0] for x in gx for y in gy], dtype=np.float64)
    gp = g @ H_inv.T
    gw = gp[:, 2]
    good = np.abs(gw) > 1e-6
    gpx = np.rint(gp[:, 0] / np.where(good, gw, 1.0)).astype(np.int64)
    gpy = np.rint(gp[:, 1] / np.where(good, gw, 1.0)).astype(np.int64)
    gin = good & (gpx >= 0) & (gpx < vw) & (gpy >= 0) & (gpy < vh)
    if int(gin.sum()) >= 8:
        purity = float((mat[np.clip(gpy, 0, vh - 1), np.clip(gpx, 0, vw - 1)] > 0)[gin].mean())
        if purity < 0.55:
            return -1.0, {}
    return mean_rate + 0.02 * int(matched.sum()), {
        "mean_rate": round(mean_rate, 4),
        "matched_lines": int(matched.sum()),
        "lines_in_frame": int(used.sum()),
    }


def _court_signature(H: np.ndarray) -> Tuple[int, ...]:
    """Symmetry-invariant key: the four projected court corners (sorted, 6px grid)."""
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return ()
    pts = []
    for x, y in ((0.0, 0.0), (COURT_W_M, 0.0), (0.0, COURT_L_M), (COURT_W_M, COURT_L_M)):
        v = H_inv @ np.array([x, y, 1.0])
        if abs(v[2]) < 1e-9:
            return ()
        pts.append((int(round(v[0] / v[2] / 6.0)), int(round(v[1] / v[2] / 6.0))))
    return tuple(c for p in sorted(pts) for c in p)


def _frame_candidates(prep: Dict[str, Any], top_k: int = 4) -> List[Tuple[float, np.ndarray]]:
    vw, vh = prep["vw"], prep["vh"]
    hl = cv2.HoughLinesP(prep["wmask"], 1, np.pi / 180, threshold=30, minLineLength=45, maxLineGap=25)
    if hl is None:
        return []
    segs: List[Tuple[float, float, float, float, float, float]] = []
    for x1, y1, x2, y2 in hl.reshape(-1, 4):
        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        if x1 > x2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        segs.append((x1, y1, x2, y2, math.hypot(x2 - x1, y2 - y1), math.degrees(math.atan2(y2 - y1, x2 - x1))))
    if len(segs) < 4:
        return []

    reps: List[Tuple[float, float, float, float, float, float]] = []
    horiz = [s for s in segs if abs(s[5]) <= 12.0 and s[4] >= 70]
    steep_l = [s for s in segs if -80.0 <= s[5] < -12.0 and s[4] >= 50]
    steep_r = [s for s in segs if 12.0 < s[5] <= 80.0 and s[4] >= 50]
    reps += _cluster_lines_by_intercept(horiz, at_x=vw * 0.5, tol=5.0, ang_tol=2.5)
    reps += _cluster_lines_by_intercept(steep_l, at_y=vh * 0.75, tol=9.0, ang_tol=4.0)
    reps += _cluster_lines_by_intercept(steep_r, at_y=vh * 0.75, tol=9.0, ang_tol=4.0)
    reps = sorted(reps, key=lambda s: s[4], reverse=True)[:10]
    if len(reps) < 4:
        return []
    abcs = [_line_abc(*r[:4]) for r in reps]

    scored: List[Tuple[float, np.ndarray]] = []
    seen = set()
    for quad in itertools.combinations(range(len(reps)), 4):
        for pair_a in ((quad[0], quad[1]), (quad[0], quad[2]), (quad[0], quad[3])):
            pair_b = tuple(i for i in quad if i not in pair_a)
            la, lb = abcs[pair_a[0]], abcs[pair_a[1]]
            lc, ld = abcs[pair_b[0]], abcs[pair_b[1]]
            p00 = _intersect_abc(la, lc)
            p01 = _intersect_abc(la, ld)
            p10 = _intersect_abc(lb, lc)
            p11 = _intersect_abc(lb, ld)
            if not (p00 and p01 and p10 and p11):
                continue
            if any(abs(p[0]) > vw * 2.5 or abs(p[1]) > vh * 2.5 for p in (p00, p01, p10, p11)):
                continue
            poly = np.array([p00, p01, p11, p10], dtype=np.float32)
            if not cv2.isContourConvex(poly) or cv2.contourArea(poly) < vw * vh * 0.04:
                continue
            src = np.array([p00, p01, p10, p11], dtype=np.float64)
            for swap in (False, True):
                for xr in _X_ROLES:
                    for yr in _Y_ROLES:
                        if swap:
                            # pair A are Y-lines (Y const), pair B are X-lines
                            dst = np.array(
                                [[xr[0], yr[0]], [xr[1], yr[0]], [xr[0], yr[1]], [xr[1], yr[1]]], dtype=np.float64
                            )
                        else:
                            dst = np.array(
                                [[xr[0], yr[0]], [xr[0], yr[1]], [xr[1], yr[0]], [xr[1], yr[1]]], dtype=np.float64
                            )
                        for flip in range(4):
                            d = dst.copy()
                            if flip & 1:
                                d[:, 0] = COURT_W_M - d[:, 0]
                            if flip & 2:
                                d[:, 1] = COURT_L_M - d[:, 1]
                            key = tuple(np.round(d.ravel(), 2)) + tuple(np.round(src.ravel(), 0))
                            if key in seen:
                                continue
                            seen.add(key)
                            H, _ = cv2.findHomography(src, d)
                            if H is None:
                                continue
                            try:
                                H_inv = np.linalg.inv(H)
                            except np.linalg.LinAlgError:
                                continue
                            # cheirality: court midpoints must stay on the same side of the camera plane
                            vf = H_inv @ np.array([COURT_W_M / 2, 0.0, 1.0])
                            vn = H_inv @ np.array([COURT_W_M / 2, COURT_L_M, 1.0])
                            vl = H_inv @ np.array([0.0, COURT_L_M / 2, 1.0])
                            vr = H_inv @ np.array([COURT_W_M, COURT_L_M / 2, 1.0])
                            if min(abs(vf[2]), abs(vn[2]), abs(vl[2]), abs(vr[2])) < 1e-6:
                                continue
                            if vf[2] * vn[2] < 0 or vl[2] * vr[2] < 0 or vf[2] * vl[2] < 0:
                                continue
                            sc, _ = score_homography(H_inv, prep)
                            if sc > 0:
                                scored.append((sc, H))
    scored.sort(key=lambda t: t[0], reverse=True)
    out: List[Tuple[float, np.ndarray]] = []
    for sc, H in scored:
        sig = _court_signature(H)
        if sig and all(sig != _court_signature(o[1]) for o in out):
            out.append((sc, H))
        if len(out) >= top_k:
            break
    return out


def auto_detect_metric_homographies(
    video_path: pathlib.Path,
    start_frame: int = 0,
    total_frames: int = 0,
    fractions: Sequence[float] = (0.15, 0.35, 0.55, 0.75, 0.92),
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Ranked distinct homographies (doubles frame, meters). Caller must validate with players."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    scope = min(n - start_frame, total_frames) if (n > 0 and total_frames > 0) else max(0, n - start_frame)
    if scope <= 0:
        cap.release()
        return []
    preps: List[Dict[str, Any]] = []
    for frac in fractions:
        f_idx = start_frame + int(round((scope - 1) * frac))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        prep = _prepare_frame(fr)
        if prep is not None:
            prep["frame_idx"] = f_idx
            preps.append(prep)
    cap.release()
    if not preps:
        return []

    cands: List[Tuple[float, np.ndarray, int]] = []
    for prep in preps[:3] if len(preps) > 3 else preps:
        for sc, H in _frame_candidates(prep):
            cands.append((sc, H, prep["frame_idx"]))
    ranked: List[Dict[str, Any]] = []
    seen_sigs = set()
    for _sc, H, f_idx in cands:
        sig = _court_signature(H)
        if not sig or sig in seen_sigs:
            continue
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            continue
        scores = [max(0.0, score_homography(H_inv, prep)[0]) for prep in preps]
        support = sum(1 for s in scores if s > 0)
        if support < max(2, (len(preps) + 1) // 2):
            continue
        seen_sigs.add(sig)
        det = score_homography(H_inv, next(p for p in preps if p["frame_idx"] == f_idx))[1]
        Hn = H / H[2, 2]
        ranked.append(
            {
                "homography_img_to_court": [float(v) for v in Hn.flatten()],
                "score": round(float(np.mean(scores)), 4),
                "best_frame_idx": f_idx,
                "line_support": det,
                "frames_checked": len(preps),
            }
        )
    ranked.sort(key=lambda r: r["score"], reverse=True)
    return ranked[:top_k]


def auto_detect_metric_homography(
    video_path: pathlib.Path,
    start_frame: int = 0,
    total_frames: int = 0,
    fractions: Sequence[float] = (0.15, 0.35, 0.55, 0.75, 0.92),
) -> Optional[Dict[str, Any]]:
    ranked = auto_detect_metric_homographies(video_path, start_frame, total_frames, fractions)
    return ranked[0] if ranked else None

def validate_metric_homography(
    H: np.ndarray,
    raw_frames_dets: Sequence[Sequence[Dict[str, Any]]],
    mode: str = "doubles",
) -> Dict[str, Any]:
    """Check observed players: feet inside the court margin and split over both halves."""
    inside = total = 0
    opp = both = 0
    in_court_frames = 0
    total_frames_with_dets = 0
    implied_heights: List[float] = []
    for dets in raw_frames_dets:
        if not dets:
            continue
        total_frames_with_dets += 1
        halves = set()
        frame_in = 0
        for d in dets:
            fp = d.get("foot_px")
            if not fp:
                continue
            v = H @ np.array([float(fp[0]), float(fp[1]), 1.0])
            if abs(v[2]) < 1e-9:
                continue
            x, y = float(v[0] / v[2]), float(v[1] / v[2])
            total += 1
            if -1.2 <= x <= COURT_W_M + 1.2 and -1.5 <= y <= COURT_L_M + 1.5:
                inside += 1
                frame_in += 1
                halves.add(y >= 6.7)
                bb = d.get("bbox_px")
                if bb and len(bb) >= 4 and float(bb[3]) - float(bb[1]) > 20.0:
                    v2 = H @ np.array([float(fp[0]) + 1.0, float(fp[1]), 1.0])
                    if abs(v2[2]) > 1e-9:
                        m_per_px = math.hypot(float(v2[0] / v2[2]) - x, float(v2[1] / v2[2]) - y)
                        implied_heights.append(m_per_px * (float(bb[3]) - float(bb[1])))
        if frame_in >= 2:
            in_court_frames += 1
        if len(dets) >= 2:
            both += 1
            if len(halves) == 2:
                opp += 1
    frac_inside = inside / total if total else 0.0
    frac_opp = opp / both if both else 0.0
    frac_frames_in = in_court_frames / total_frames_with_dets if total_frames_with_dets else 0.0
    # Upright in-court players: meters-per-pixel along image X times bbox height ~ body height.
    med_h = float(np.median(implied_heights)) if len(implied_heights) >= 6 else None
    height_ok = med_h is None or 1.3 <= med_h <= 2.3
    # Accept either high overall in-court ratio OR crowded-club scenes where every frame has >=2 in-court players
    # split across both halves with plausible human body height (bench spectators outside lines ignored).
    inside_ok = (frac_inside >= 0.80) or (frac_inside >= 0.35 and frac_frames_in >= 0.70 and frac_opp >= 0.65)
    return {
        "ok": bool(inside >= 6 and inside_ok and frac_opp >= 0.40 and height_ok),
        "implied_height_m": None if med_h is None else round(med_h, 3),
        "inside_frac": round(frac_inside, 3),
        "opposite_halves_frac": round(frac_opp, 3),
        "samples": total,
    }


def mask_implausible_motion(
    traj: Sequence[Optional[Tuple[float, float]]],
    fps: float,
    max_speed_mps: float,
    window_sec: float = 0.20,
) -> Tuple[List[Optional[Tuple[float, float]]], int]:
    """Mark windows whose foot speed is not humanly possible as unmeasured (None).

    This is not clamping: the impossible values are dropped, never replaced by a cap.
    Returns (new_traj, number_of_dropped_frames).
    """
    n = len(traj)
    w = max(2, int(round(fps * window_sec)))
    bad = np.zeros(n, dtype=bool)
    for i in range(w, n):
        a, b = traj[i - w], traj[i]
        if a is None or b is None:
            continue
        if math.hypot(b[0] - a[0], b[1] - a[1]) * fps / w > max_speed_mps:
            bad[max(0, i - w - w) : min(n, i + w + 1)] = True
    out = [None if bad[i] else traj[i] for i in range(n)]
    return out, int(bad.sum() - sum(1 for i in range(n) if bad[i] and traj[i] is None))