from __future__ import annotations
import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


def calibrate_court(
    calib_points: List[Dict[str, Any]],
    mode: str = "doubles",
    ransac_thresh_m: float = 0.25,
) -> Dict[str, Any]:
    if len(calib_points) < 4:
        raise ValueError(f"Need at least 4 calibration points, got {len(calib_points)}")

    width_m = 6.1 if mode == "doubles" else 5.18
    length_m = 13.4
    net_y_m = 6.7

    src = np.array([p.get("px") or p.get("img_px") for p in calib_points], dtype=np.float64)
    dst = np.array([p.get("court_m") for p in calib_points], dtype=np.float64)

    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransacReprojThreshold=ransac_thresh_m)
    if H is None:
        raise ValueError("Failed to compute homography")

    inliers = mask.ravel().astype(bool) if mask is not None else np.ones(len(calib_points), dtype=bool)
    errors_m: List[float] = []
    for idx, (pt_px, pt_m) in enumerate(zip(src, dst)):
        if not inliers[idx] and np.sum(inliers) >= 4:
            continue
        vec = H @ np.array([pt_px[0], pt_px[1], 1.0], dtype=np.float64)
        proj_x = float(vec[0] / vec[2])
        proj_y = float(vec[1] / vec[2])
        errors_m.append(math.hypot(proj_x - float(pt_m[0]), proj_y - float(pt_m[1])))

    reproj_error_m = round(float(np.mean(errors_m)) if errors_m else 999.0, 4)
    h_flat = [round(float(v), 8) for v in H.flatten()]

    return {
        "mode": mode,
        "dims_m": {"width": width_m, "length": length_m, "net_y": net_y_m},
        "calib_points": calib_points,
        "homography_img_to_court": h_flat,
        "reproj_error_m": reproj_error_m,
        "inlier_count": int(np.sum(inliers)),
    }


def render_court_grid(frame_bgr: np.ndarray, court_meta: Dict[str, Any]) -> np.ndarray:
    out = frame_bgr.copy()
    H = np.array(court_meta["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
    H_inv = np.linalg.inv(H)
    w_m = float(court_meta["dims_m"]["width"])
    l_m = float(court_meta["dims_m"]["length"])
    net_y = float(court_meta["dims_m"]["net_y"])

    def c2p(xm: float, ym: float) -> Tuple[int, int]:
        v = H_inv @ np.array([xm, ym, 1.0], dtype=np.float64)
        return int(round(v[0] / v[2])), int(round(v[1] / v[2]))

    grid_lines = [
        ((0.0, 0.0), (w_m, 0.0)),
        ((w_m, 0.0), (w_m, l_m)),
        ((w_m, l_m), (0.0, l_m)),
        ((0.0, l_m), (0.0, 0.0)),
        ((0.0, net_y), (w_m, net_y)),
        ((0.0, net_y - 1.98), (w_m, net_y - 1.98)),
        ((0.0, net_y + 1.98), (w_m, net_y + 1.98)),
        ((w_m / 2, 0.0), (w_m / 2, net_y - 1.98)),
        ((w_m / 2, net_y + 1.98), (w_m / 2, l_m)),
    ]
    for (x1, y1), (x2, y2) in grid_lines:
        col = (0, 230, 255) if y1 == net_y and y2 == net_y else (50, 255, 120)
        cv2.line(out, c2p(x1, y1), c2p(x2, y2), col, 2)

    for pt in court_meta["calib_points"]:
        px, py = int(round(pt["px"][0])), int(round(pt["px"][1]))
        cv2.circle(out, (px, py), 6, (0, 80, 255), -1)

    cv2.putText(
        out,
        f"mode={court_meta['mode']} reproj_err={court_meta['reproj_error_m']:.3f}m",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    return out


def _line_abc(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float, float]:
    a = y2 - y1
    b = x1 - x2
    c = a * x1 + b * y1
    return a, b, c


def _intersect_abc(l1: Tuple[float, float, float], l2: Tuple[float, float, float]) -> Optional[List[float]]:
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None
    return [(b2 * c1 - b1 * c2) / det, (a1 * c2 - a2 * c1) / det]


def _extract_court_mat_masks(frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Build (dilated convex hull, clean floor) masks of painted green/blue court mat."""
    vh, vw = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Green / teal / blue indoor badminton court mats
    mat_mask = (
        ((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 112))
        & (hsv[:, :, 1] >= 38)
        & (hsv[:, :, 2] >= 45)
    ).astype(np.uint8) * 255
    mat_mask[: int(vh * 0.22), :] = 0
    if int(np.count_nonzero(mat_mask)) < int(vw * vh * 0.08):
        return None, None
    # Open before closing so thin vertical reflections/pillars do not bridge floor to upper walls
    mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mat_mask)
    if num_lbl <= 1:
        return None, None
    best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[best_lbl, cv2.CC_STAT_AREA]) < int(vw * vh * 0.08):
        return None, None
    clean = (labels == best_lbl).astype(np.uint8) * 255
    # Fill player occlusions inside mat convex hull & slightly dilate to preserve outer white boundary lines
    pts = cv2.findNonZero(clean)
    if pts is None:
        return None, None
    hull_img = np.zeros_like(clean)
    cv2.fillConvexPoly(hull_img, cv2.convexHull(pts), 255)
    return cv2.dilate(hull_img, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))), clean


def _extract_court_mat_mask(frame: np.ndarray) -> Optional[np.ndarray]:
    """Build dilated mask of painted green/blue court mat to exclude dark arena banners if a colored mat is present."""
    return _extract_court_mat_masks(frame)[0]


def _cluster_lines_by_intercept(
    lines_list: List[Tuple[float, float, float, float, float, float]],
    at_y: Optional[float] = None,
    at_x: Optional[float] = None,
    tol: float = 16.0,
    ang_tol: float = 6.0,
) -> List[Tuple[float, float, float, float, float, float]]:
    """Group near-collinear segments without chaining and fit one Huber line per group."""
    if not lines_list:
        return []
    keyed: List[Tuple[float, Tuple[float, float, float, float, float, float]]] = []
    for item in lines_list:
        x1, y1, x2, y2, length, ang = item
        if at_x is not None:
            dx = x2 - x1
            pos = y1 + ((y2 - y1) / dx) * (at_x - x1) if abs(dx) > 1e-3 else (y1 + y2) * 0.5
        elif at_y is not None:
            dy = y2 - y1
            pos = x1 + ((x2 - x1) / dy) * (at_y - y1) if abs(dy) > 1e-3 else (x1 + x2) * 0.5
        else:
            pos = 0.0
        keyed.append((pos, item))
    keyed.sort(key=lambda t: t[0])

    clusters: List[List[Tuple[float, Tuple[float, float, float, float, float, float]]]] = []
    for pos, item in keyed:
        best_cl: Optional[List[Tuple[float, Tuple[float, float, float, float, float, float]]]] = None
        best_d = 1e9
        for cl in clusters:
            w_sum = sum(t[1][4] for t in cl)
            c_pos = sum(t[0] * t[1][4] for t in cl) / max(1e-6, w_sum)
            c_ang = sum(t[1][5] * t[1][4] for t in cl) / max(1e-6, w_sum)
            d = abs(pos - c_pos)
            if d <= tol and abs(item[5] - c_ang) <= ang_tol and d < best_d:
                best_d = d
                best_cl = cl
        if best_cl is not None:
            best_cl.append((pos, item))
        else:
            clusters.append([(pos, item)])

    reps: List[Tuple[float, float, float, float, float, float]] = []
    for cl in clusters:
        # Sample along each segment proportionally to length so long segments dominate Huber fit
        sample_pts: List[List[float]] = []
        total_len = 0.0
        for _, it in cl:
            x1, y1, x2, y2, ln, _ = it
            total_len += ln
            n_s = max(2, min(16, int(round(ln / 25.0)) + 1))
            for t in np.linspace(0.0, 1.0, n_s):
                sample_pts.append([x1 + float(t) * (x2 - x1), y1 + float(t) * (y2 - y1)])
        if len(cl) >= 2:
            arr_pts = np.array(sample_pts, dtype=np.float32)
            vx, vy, x0, y0 = [float(v) for v in cv2.fitLine(arr_pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()]
            span = max(250.0, total_len * 0.5)
            rx1, ry1 = x0 - vx * span, y0 - vy * span
            rx2, ry2 = x0 + vx * span, y0 + vy * span
            if rx1 > rx2:
                rx1, ry1, rx2, ry2 = rx2, ry2, rx1, ry1
            reps.append((rx1, ry1, rx2, ry2, total_len, math.degrees(math.atan2(ry2 - ry1, rx2 - rx1))))
        else:
            reps.append(cl[0][1])
    return reps


def _project_corners_from_role(
    src4: List[List[float]],
    role: Tuple[float, float],
    w_m: float,
) -> Optional[np.ndarray]:
    """Project 4 image intersections tagged with (y_far_m, y_near_m) back to full [0..13.4m] court corners."""
    yf_m, yn_m = role
    dst4 = np.array([[0.0, yf_m], [w_m, yf_m], [0.0, yn_m], [w_m, yn_m]], dtype=np.float64)
    H, _ = cv2.findHomography(np.array(src4, dtype=np.float64), dst4)
    if H is None:
        return None
    try:
        H_inv = np.linalg.inv(H)
    except Exception:
        return None
    out: List[List[float]] = []
    for xm, ym in ((0.0, 0.0), (w_m, 0.0), (0.0, 13.4), (w_m, 13.4)):
        v = H_inv @ np.array([xm, ym, 1.0], dtype=np.float64)
        if abs(float(v[2])) < 1e-6:
            return None
        out.append([float(v[0] / v[2]), float(v[1] / v[2])])
    return np.array(out, dtype=np.float64)


def detect_court_corners_single_frame(frame: np.ndarray, mode: str = "doubles") -> Optional[np.ndarray]:
    """Detect 4 court corners [far_left, far_right, near_left, near_right] across rear, low-angle, and oblique views."""
    vh, vw = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    mat_mask, clean_mat = _extract_court_mat_masks(frame)

    base_wmask = ((gray > 142) & (tophat > 12)).astype(np.uint8) * 255
    base_wmask[: int(vh * 0.16), :] = 0
    if mat_mask is not None:
        masked_wmask = cv2.bitwise_and(base_wmask, mat_mask)
        if int(np.count_nonzero(masked_wmask)) > int(vw * vh * 0.002):
            line_wmask = masked_wmask
        else:
            line_wmask = base_wmask
    else:
        line_wmask = base_wmask
    score_wmask = (line_wmask > 0).astype(np.uint8)

    w_m = 6.1 if mode == "doubles" else 5.18
    candidates: List[np.ndarray] = []

    # Hypothesis Family A: Morphological closed white-line hull across multiple closing sizes
    for k_sz in (19, 35, 45):
        closed_grid = cv2.morphologyEx(line_wmask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_sz, k_sz)))
        contours, _ = cv2.findContours(closed_grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) <= (vw * vh * 0.08):
            continue
        hull = cv2.convexHull(largest)
        peri = cv2.arcLength(hull, True)
        for eps in np.linspace(0.015, 0.07, 14):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                pts = approx.reshape(4, 2).astype(np.float64)
                border_hits = sum(1 for x, y in pts if x <= 3 or x >= vw - 4 or y <= int(vh * 0.18) or y >= vh - 4)
                if border_hits <= 1:
                    pts = pts[np.argsort(pts[:, 1])]
                    far = pts[:2][np.argsort(pts[:2, 0])]
                    near = pts[2:][np.argsort(pts[2:, 0])]
                    if far[1, 0] > far[0, 0] and near[1, 0] > near[0, 0] and near[0, 1] > far[0, 1]:
                        candidates.append(np.array([far[0], far[1], near[0], near[1]], dtype=np.float64))
                        break

    # Hypothesis Family B: HoughLinesP line-intersection (rear, low-angle cropped, and oblique corner cameras)
    min_h_len = max(40, int(vw * 0.07))
    hlines = cv2.HoughLinesP(line_wmask, 1, np.pi / 180, threshold=35, minLineLength=min_h_len, maxLineGap=25)
    if hlines is not None and len(hlines) >= 4:
        segs = hlines.reshape(-1, 4)
        horiz: List[Tuple[float, float, float, float, float, float]] = []
        left_diag: List[Tuple[float, float, float, float, float, float]] = []
        right_diag: List[Tuple[float, float, float, float, float, float]] = []
        neg_all: List[Tuple[float, float, float, float, float, float]] = []
        pos_all: List[Tuple[float, float, float, float, float, float]] = []

        for l_arr in segs:
            x1, y1, x2, y2 = [float(v) for v in l_arr]
            if x1 > x2:
                x1, y1, x2, y2 = x2, y2, x1, y1
            length = math.hypot(x2 - x1, y2 - y1)
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
            xm = (x1 + x2) * 0.5
            if abs(ang) <= 18.0 and length >= min_h_len:
                horiz.append((x1, y1, x2, y2, length, ang))
            if -82.0 <= ang <= -12.0 and xm < vw * 0.58 and length >= min_h_len * 0.7:
                left_diag.append((x1, y1, x2, y2, length, ang))
            if 12.0 <= ang <= 82.0 and xm > vw * 0.42 and length >= min_h_len * 0.7:
                right_diag.append((x1, y1, x2, y2, length, ang))
            if -75.0 <= ang <= -3.0 and length >= min_h_len * 0.85:
                neg_all.append((x1, y1, x2, y2, length, ang))
            if 2.0 <= ang <= 75.0 and length >= min_h_len * 0.85:
                pos_all.append((x1, y1, x2, y2, length, ang))

        # B1: Rear / Low-angle symmetric camera (with full and cropped baseline role hypotheses)
        if horiz and left_diag and right_diag:
            h_tol = max(3.5, min(10.0, vh * 0.008))
            s_tol = max(6.0, min(16.0, vw * 0.012))
            h_reps = _cluster_lines_by_intercept(horiz, at_x=vw * 0.5, tol=h_tol, ang_tol=5.0)
            l_reps = _cluster_lines_by_intercept(left_diag, at_y=vh * 0.65, tol=s_tol, ang_tol=6.0)
            r_reps = _cluster_lines_by_intercept(right_diag, at_y=vh * 0.65, tol=s_tol, ang_tol=6.0)

            h_strong = [it for it in h_reps if it[4] >= vw * 0.14 and abs(it[5]) <= 10.0]
            if len(h_strong) >= 2:
                h_reps = h_strong
            l_strong = [it for it in l_reps if it[4] >= vh * 0.16]
            if l_strong:
                l_reps = l_strong
            r_strong = [it for it in r_reps if it[4] >= vh * 0.16]
            if r_strong:
                r_reps = r_strong

            def _y_mid(it: Tuple[float, float, float, float, float, float]) -> float:
                dx = it[2] - it[0]
                return it[1] + ((it[3] - it[1]) / dx) * (vw * 0.5 - it[0]) if abs(dx) > 1e-3 else (it[1] + it[3]) * 0.5

            def _x_mid(it: Tuple[float, float, float, float, float, float]) -> float:
                dy = it[3] - it[1]
                return it[0] + ((it[2] - it[0]) / dy) * (vh * 0.65 - it[1]) if abs(dy) > 1e-3 else (it[0] + it[2]) * 0.5

            h_reps.sort(key=_y_mid)
            l_reps.sort(key=_x_mid)
            r_reps.sort(key=_x_mid, reverse=True)

            far_cands = [it for it in h_reps if _y_mid(it) <= vh * 0.72][:7] or h_reps[:4]
            near_cands = list(reversed([it for it in h_reps if _y_mid(it) >= vh * 0.45][-5:])) or list(reversed(h_reps[-4:]))
            for fl in far_cands:
                y_f = _y_mid(fl)
                l_far = _line_abc(*fl[:4])
                for nl in near_cands:
                    y_n = _y_mid(nl)
                    if y_n - y_f < vh * 0.12 or abs(fl[5] - nl[5]) > 8.0:
                        continue
                    l_near = _line_abc(*nl[:4])
                    for ll in l_reps[:4]:
                        l_left = _line_abc(*ll[:4])
                        for rl in r_reps[:4]:
                            l_right = _line_abc(*rl[:4])
                            p1 = _intersect_abc(l_left, l_far)
                            p2 = _intersect_abc(l_right, l_far)
                            p5 = _intersect_abc(l_left, l_near)
                            p6 = _intersect_abc(l_right, l_near)
                            if not (p1 and p2 and p5 and p6):
                                continue
                            candidates.append(np.array([p1, p2, p5, p6], dtype=np.float64))
                            for role in ((0.0, 8.68), (0.0, 12.64), (4.72, 13.4)):
                                proj = _project_corners_from_role([p1, p2, p5, p6], role, w_m)
                                if proj is not None:
                                    candidates.append(proj)

        # B2: Oblique corner camera (both sidelines slope negative and transverse lines slope positive, or vice versa)
        def _add_oblique_candidates(
            side_segs: List[Tuple[float, float, float, float, float, float]],
            trans_segs: List[Tuple[float, float, float, float, float, float]],
        ) -> None:
            if len(side_segs) < 2 or len(trans_segs) < 2:
                return
            s_reps = _cluster_lines_by_intercept(side_segs, at_y=vh * 0.65, tol=max(10.0, vw * 0.015), ang_tol=5.0)
            t_reps = _cluster_lines_by_intercept(trans_segs, at_x=vw * 0.5, tol=max(6.0, vh * 0.012), ang_tol=4.0)
            s_reps = [it for it in s_reps if it[4] >= min(vw, vh) * 0.30]
            t_reps = [it for it in t_reps if it[4] >= min(vw, vh) * 0.25]
            if len(s_reps) < 2 or len(t_reps) < 2:
                return

            def _xm_s(it: Tuple[float, float, float, float, float, float]) -> float:
                dy = it[3] - it[1]
                return it[0] + ((it[2] - it[0]) / dy) * (vh * 0.65 - it[1]) if abs(dy) > 1e-3 else (it[0] + it[2]) * 0.5

            def _ym_t(it: Tuple[float, float, float, float, float, float]) -> float:
                dx = it[2] - it[0]
                return it[1] + ((it[3] - it[1]) / dx) * (vw * 0.5 - it[0]) if abs(dx) > 1e-3 else (it[1] + it[3]) * 0.5

            s_reps.sort(key=_xm_s)
            t_reps.sort(key=_ym_t)
            for fl in t_reps[:4]:
                lf = _line_abc(*fl[:4])
                for nl in reversed(t_reps[-4:]):
                    if _ym_t(nl) - _ym_t(fl) < vh * 0.07:
                        continue
                    ln_ = _line_abc(*nl[:4])
                    for ll in s_reps[:3]:
                        l_l = _line_abc(*ll[:4])
                        for rl in reversed(s_reps[-3:]):
                            if _xm_s(rl) - _xm_s(ll) < vw * 0.15:
                                continue
                            l_r = _line_abc(*rl[:4])
                            p1 = _intersect_abc(l_l, lf)
                            p2 = _intersect_abc(l_r, lf)
                            p5 = _intersect_abc(l_l, ln_)
                            p6 = _intersect_abc(l_r, ln_)
                            if not (p1 and p2 and p5 and p6):
                                continue
                            for role in (
                                (0.0, 13.4),
                                (0.0, 8.68),
                                (0.0, 12.64),
                                (0.76, 13.4),
                                (0.76, 8.68),
                                (0.76, 12.64),
                                (4.72, 13.4),
                                (4.72, 8.68),
                                (4.72, 12.64),
                            ):
                                proj = _project_corners_from_role([p1, p2, p5, p6], role, w_m)
                                if proj is not None:
                                    candidates.append(proj)

        _add_oblique_candidates(neg_all, pos_all)
        _add_oblique_candidates(pos_all, neg_all)

    best_corners = None
    best_sc = -1.0
    for cand in candidates:
        sc = score_court_corners(
            cand,
            frame,
            mode=mode,
            wmask_pre=score_wmask,
            gray_pre=gray,
            line_wmask_pre=line_wmask,
            clean_mat=clean_mat,
        )
        if sc > best_sc:
            best_sc = sc
            best_corners = cand
    return best_corners if best_corners is not None else (candidates[0] if candidates else None)


def score_court_corners(
    corners_px: np.ndarray,
    frame: np.ndarray,
    mode: str = "doubles",
    *,
    wmask_pre: Optional[np.ndarray] = None,
    gray_pre: Optional[np.ndarray] = None,
    line_wmask_pre: Optional[np.ndarray] = None,
    clean_mat: Optional[np.ndarray] = None,
) -> float:
    """Score candidate corners against BWF trapezoid sanity, perspective foreshortening, and court-line support."""
    if corners_px is None or len(corners_px) != 4:
        return -1.0
    vh, vw = frame.shape[:2]
    far_left, far_right, near_left, near_right = corners_px

    for pt in corners_px:
        if pt[0] < -vw * 0.65 or pt[0] > vw * 1.65 or pt[1] < -vh * 0.45 or pt[1] > vh * 1.65:
            return -1.0

    if not (far_left[1] < near_left[1] and far_right[1] < near_right[1]):
        return -1.0
    if max(float(far_left[1]), float(far_right[1])) >= min(float(near_left[1]), float(near_right[1])):
        return -1.0
    if not (far_left[0] < far_right[0] and near_left[0] < near_right[0]):
        return -1.0

    far_w = float(np.linalg.norm(far_right - far_left))
    near_w = float(np.linalg.norm(near_right - near_left))
    if far_w < max(20.0, vw * 0.22) or near_w < 20.0:
        return -1.0
    if far_w > 1.35 * near_w or far_w < 0.15 * near_w:
        return -1.0
    ang_far = math.degrees(math.atan2(float(far_right[1] - far_left[1]), float(far_right[0] - far_left[0])))
    ang_near = math.degrees(math.atan2(float(near_right[1] - near_left[1]), float(near_right[0] - near_left[0])))
    if abs(ang_far) > 42.0 or abs(ang_near) > 42.0 or abs(ang_far - ang_near) > 38.0:
        return -1.0
    avg_dy = 0.5 * (float(near_left[1] - far_left[1]) + float(near_right[1] - far_right[1]))
    # Reject sideways net-post views whose horizontal span dwarfs court depth
    if far_w > vw * 0.78 or near_w > vw * 1.35 or (near_w / max(1.0, avg_dy)) > 4.8:
        return -1.0

    # Clockwise quad order [FL, FR, NR, NL] (never bowtie [FL, FR, NL, NR])
    poly = np.array([far_left, far_right, near_right, near_left], dtype=np.float32)
    if not cv2.isContourConvex(poly):
        return -1.0
    area = cv2.contourArea(poly)
    if area < (vw * vh * 0.05) or area > (vw * vh * 1.8):
        return -1.0

    # Skip uniform black / intro slides
    gray = gray_pre if gray_pre is not None else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x_min_b, y_min_b = max(0, int(min(far_left[0], near_left[0]))), max(0, int(min(far_left[1], far_right[1])))
    x_max_b, y_max_b = min(vw, int(max(far_right[0], near_right[0]))), min(vh, int(max(near_left[1], near_right[1])))
    if x_max_b > x_min_b + 8 and y_max_b > y_min_b + 8:
        roi = gray[y_min_b:y_max_b, x_min_b:x_max_b]
        if float(np.std(roi)) < 5.0 and float(np.mean(roi)) < 14.0:
            return -1.0

    w_m = 6.1 if mode == "doubles" else 5.18
    corners_m = np.array([[0.0, 0.0], [w_m, 0.0], [0.0, 13.4], [w_m, 13.4]], dtype=np.float64)
    H, _ = cv2.findHomography(corners_px, corners_m)
    if H is None:
        return -1.0
    try:
        H_inv = np.linalg.inv(H)
    except Exception:
        return -1.0

    # Check projective foreshortening and center-of-frame court placement
    v_far = H_inv @ np.array([w_m * 0.5, 0.0, 1.0], dtype=np.float64)
    v_mid = H_inv @ np.array([w_m * 0.5, 6.7, 1.0], dtype=np.float64)
    v_near = H_inv @ np.array([w_m * 0.5, 13.4, 1.0], dtype=np.float64)
    if abs(float(v_far[2])) < 1e-6 or abs(float(v_mid[2])) < 1e-6 or abs(float(v_near[2])) < 1e-6:
        return -1.0
    net_cx = float(v_mid[0] / v_mid[2])
    if net_cx < vw * 0.22 or net_cx > vw * 0.78:
        return -1.0
    dy_far = float(v_mid[1] / v_mid[2] - v_far[1] / v_far[2])
    dy_near = float(v_near[1] / v_near[2] - v_mid[1] / v_mid[2])
    if dy_far <= 5.0 or dy_near <= 5.0 or dy_far > dy_near * 1.15:
        return -1.0

    mat_factor = 1.0
    if clean_mat is not None:
        far_hits = far_tot = near_hits = near_tot = 0
        for cx in np.linspace(0.6, w_m - 0.6, 6):
            for cy in (1.2, 3.0, 5.2, 8.2, 10.5, 12.2):
                v = H_inv @ np.array([float(cx), cy, 1.0], dtype=np.float64)
                if abs(float(v[2])) < 1e-6:
                    continue
                px = int(round(float(v[0] / v[2])))
                py = int(round(float(v[1] / v[2])))
                if 0 <= px < vw and 0 <= py < vh:
                    hit = 1 if clean_mat[py, px] > 0 else 0
                    if cy < 6.7:
                        far_tot += 1
                        far_hits += hit
                    else:
                        near_tot += 1
                        near_hits += hit
        far_purity = (far_hits / far_tot) if far_tot > 0 else 0.0
        near_purity = (near_hits / near_tot) if near_tot > 0 else 0.0
        if far_purity < 0.35 or (near_tot >= 4 and near_purity < 0.35):
            return -1.0
        mat_factor = 0.7 + 0.3 * min(far_purity, near_purity if near_tot >= 4 else far_purity)

    if wmask_pre is not None:
        wmask = wmask_pre
    else:
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
        wmask = ((gray > 142) & (tophat > 12)).astype(np.uint8)

    def _eval_line_set(line_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]]) -> Tuple[float, int]:
        tot = 0
        hits = 0
        for (x1, y1), (x2, y2) in line_segs:
            for t in np.linspace(0.05, 0.95, 18):
                cx = x1 + t * (x2 - x1)
                cy = y1 + t * (y2 - y1)
                v = H_inv @ np.array([cx, cy, 1.0], dtype=np.float64)
                if abs(float(v[2])) < 1e-6:
                    continue
                px = int(round(float(v[0] / v[2])))
                py = int(round(float(v[1] / v[2])))
                if 0 <= px < vw and 0 <= py < vh:
                    tot += 1
                    if np.any(wmask[max(0, py - 2) : min(vh, py + 3), max(0, px - 2) : min(vw, px + 3)] > 0):
                        hits += 1
        return ((hits / tot) if tot > 0 else 0.0), tot

    outer_rates: List[float] = []
    for seg in [((0.0, 0.0), (w_m, 0.0)), ((0.0, 13.4), (w_m, 13.4)), ((0.0, 0.0), (0.0, 13.4)), ((w_m, 0.0), (w_m, 13.4))]:
        r_e, tot_e = _eval_line_set([seg])
        if tot_e >= 4:
            outer_rates.append(r_e)
    if len(outer_rates) < 3:
        return -1.0

    far_rate, _ = _eval_line_set([((0.0, 0.0), (w_m, 0.0))])
    left_rate, left_tot = _eval_line_set([((0.0, 0.0), (0.0, 13.4))])
    right_rate, right_tot = _eval_line_set([((w_m, 0.0), (w_m, 13.4))])
    if (left_tot >= 6 and left_rate < 0.32) or (right_tot >= 6 and right_rate < 0.32):
        return -1.0
    outer_rate = float(np.mean(outer_rates))

    r_472, tot_472 = _eval_line_set([((0.0, 4.72), (w_m, 4.72))])
    r_868, tot_868 = _eval_line_set([((0.0, 8.68), (w_m, 8.68))])
    core_int_rate, _ = _eval_line_set([
        ((0.0, 4.72), (w_m, 4.72)),
        ((0.0, 8.68), (w_m, 8.68)),
        ((w_m * 0.5, 0.0), (w_m * 0.5, 4.72)),
        ((w_m * 0.5, 8.68), (w_m * 0.5, 13.4)),
    ])
    # A cropped-edge court (only 3 outer edges inside frame) requires both service lines to confirm scale
    if len(outer_rates) < 4 and (
        core_int_rate < 0.40
        or (tot_472 >= 6 and r_472 < 0.25)
        or (tot_868 >= 6 and r_868 < 0.25)
    ):
        return -1.0

    bwf_extra = [
        ((0.0, 0.76), (w_m, 0.76)),
        ((0.0, 12.64), (w_m, 12.64)),
    ]
    if mode == "doubles":
        bwf_extra.extend([((0.46, 0.0), (0.46, 13.4)), ((w_m - 0.46, 0.0), (w_m - 0.46, 13.4))])
    else:
        bwf_extra.extend([((-0.46, 0.0), (-0.46, 13.4)), ((w_m + 0.46, 0.0), (w_m + 0.46, 13.4))])
    extra_int_rate, _ = _eval_line_set(bwf_extra)

    cov_bonus = 0.0
    if line_wmask_pre is not None:
        tot_w = int(np.count_nonzero(line_wmask_pre))
        if tot_w > 0:
            qmask = np.zeros((vh, vw), dtype=np.uint8)
            cv2.fillConvexPoly(qmask, np.round(poly).astype(np.int32), 255)
            qmask = cv2.dilate(qmask, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
            inside_w = int(np.count_nonzero(cv2.bitwise_and(line_wmask_pre, qmask)))
            cov_bonus = 0.09 * (inside_w / tot_w)

    full_bonus = 0.08 if len(outer_rates) == 4 else 0.0
    score = (0.44 * outer_rate + 0.29 * core_int_rate + 0.20 * extra_int_rate + cov_bonus + full_bonus) * mat_factor
    if far_rate < 0.20:
        score *= 0.55
    if min(outer_rates) < 0.22:
        score *= 0.70
    has_internal = extra_int_rate >= 0.20 or (r_472 >= 0.25 and r_868 >= 0.25)
    if has_internal and ((tot_472 >= 6 and r_472 < 0.25) or (tot_868 >= 6 and r_868 < 0.25)):
        score *= 0.65
    return round(float(score), 4)


def measure_calibrated_line_support(
    frame_bgr: np.ndarray,
    H_inv: np.ndarray,
    dims_m: Dict[str, float],
) -> float:
    """Measure ratio of calibrated court line samples landing on thin white court paint in a frame."""
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0
    vh, vw = frame_bgr.shape[:2]
    if vh <= 0 or vw <= 0:
        return 0.0
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    wmask = ((gray > 145) & (tophat > 12)).astype(np.uint8)

    w_m = float(dims_m.get("width", 6.1))
    l_m = float(dims_m.get("length", 13.4))
    net_y = float(dims_m.get("net_y", 6.7))
    line_segs = [
        ((0.0, 0.0), (w_m, 0.0)),
        ((0.0, l_m), (w_m, l_m)),
        ((0.0, 0.0), (0.0, l_m)),
        ((w_m, 0.0), (w_m, l_m)),
        ((0.0, max(0.5, net_y - 1.98)), (w_m, max(0.5, net_y - 1.98))),
        ((0.0, min(l_m - 0.5, net_y + 1.98)), (w_m, min(l_m - 0.5, net_y + 1.98))),
    ]
    ts = np.linspace(0.06, 0.94, 12)
    tot = 0
    hits = 0
    for (x1, y1), (x2, y2) in line_segs:
        for t in ts:
            cx = x1 + float(t) * (x2 - x1)
            cy = y1 + float(t) * (y2 - y1)
            v = H_inv @ np.array([cx, cy, 1.0], dtype=np.float64)
            if abs(float(v[2])) < 1e-6:
                continue
            px = int(round(float(v[0] / v[2])))
            py = int(round(float(v[1] / v[2])))
            if 0 <= px < vw and 0 <= py < vh:
                tot += 1
                if np.any(wmask[max(0, py - 2) : min(vh, py + 3), max(0, px - 2) : min(vw, px + 3)] > 0):
                    hits += 1
    return (hits / tot) if tot > 0 else 0.0


def auto_detect_court_points(
    video_path: pathlib.Path,
    mode: str = "doubles",
    max_search_frames: int = 300,
    sample_stride: int = 15,
    custom_frames: Optional[List[int]] = None,
    *,
    max_frames: int = 0,
    frame_cache: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Look for court consensus near the start before seeking farther into the analysis range."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"calib_points": [], "fallback_manual": True}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    scope = min(total_frames, max_frames) if total_frames > 0 and max_frames > 0 else max(total_frames, max_frames)

    # Build candidate frame indices across middle + early + late segments (skips intro/title screens)
    candidate_indices: List[int] = []
    if custom_frames:
        for cf in custom_frames:
            if isinstance(cf, int) and 0 <= cf and (cf < scope or scope <= 0):
                candidate_indices.append(cf)

    limit = min(max_search_frames, scope - 1) if scope > 0 else max_search_frames
    candidate_indices.extend(idx for idx in (0, 30, 90, 180, 300) if idx <= limit)

    if scope > 0:
        mid_fractions = (0.50, 0.35, 0.65, 0.25, 0.75, 0.42)
        for frac in mid_fractions:
            candidate_indices.append(int(round((scope - 1) * frac)))

    # Ensure uniqueness and preserve search order
    seen = set()
    scan_indices = []
    for idx in candidate_indices:
        if idx not in seen:
            seen.add(idx)
            scan_indices.append(idx)
    if not scan_indices:
        scan_indices = [0]

    candidates: List[Dict[str, Any]] = []
    vw, vh = 0, 0
    next_frame_idx = 0
    cache_score = -1.0

    for f_idx in scan_indices:
        if f_idx != next_frame_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        next_frame_idx = f_idx + 1 if ok else -1
        if not ok or frame is None:
            continue
        vh, vw = frame.shape[:2]
        corners = detect_court_corners_single_frame(frame, mode=mode)
        if corners is not None:
            score = score_court_corners(corners, frame, mode=mode)
            if score >= 0.50:
                candidates.append({
                    "frame_idx": f_idx,
                    "corners_px": corners,
                    "score": score,
                })
                if frame_cache is not None and score > cache_score:
                    frame_cache.clear()
                    frame_cache[f_idx] = frame
                    cache_score = score
                if score >= 0.51:
                    c_tol = max(12.0, min(24.0, vw * 0.02))
                    consensus_hits = sum(
                        1
                        for c in candidates
                        if c["score"] >= 0.51
                        and float(np.max(np.linalg.norm(corners - c["corners_px"], axis=1))) <= c_tol
                    )
                    if consensus_hits >= 3:
                        break

    cap.release()

    if vw <= 0 or vh <= 0:
        return {"calib_points": [], "fallback_manual": True}

    fallback_manual = False
    best_frame_idx = 0
    best_score = 0.0

    if not candidates:
        fallback_manual = True
        corners_px = np.array(
            [
                [vw * 0.28, vh * 0.44],
                [vw * 0.72, vh * 0.44],
                [vw * 0.10, vh * 0.82],
                [vw * 0.90, vh * 0.82],
            ],
            dtype=np.float64,
        )
    else:
        cluster_tol = max(12.0, min(24.0, vw * 0.02))
        max_sc = max(c["score"] for c in candidates)
        valid_cands = [c for c in candidates if c["score"] >= 0.50] if max_sc >= 0.70 else candidates

        # Cluster candidate detections by corner Euclidean distance
        clusters: List[List[Dict[str, Any]]] = []
        for cand in valid_cands:
            matched_cl = None
            for cl in clusters:
                max_d = float(np.max(np.linalg.norm(cand["corners_px"] - cl[0]["corners_px"], axis=1)))
                if max_d <= cluster_tol:
                    matched_cl = cl
                    break
            if matched_cl is not None:
                matched_cl.append(cand)
            else:
                clusters.append([cand])

        clusters.sort(key=lambda cl: sum(c["score"] ** 2 for c in cl), reverse=True)
        best_cl = clusters[0]
        best_cand = max(best_cl, key=lambda c: c["score"])
        strong_members = [c for c in best_cl if c["score"] >= best_cand["score"] - 0.10] or best_cl

        # Use median coordinates across high-scoring consensus members for jitter-free stability
        corners_px = np.median([c["corners_px"] for c in strong_members], axis=0).astype(np.float64)
        best_frame_idx = best_cand["frame_idx"]
        best_score = best_cand["score"]

    w_m = 6.1 if mode == "doubles" else 5.18
    corners_m = np.array([[0.0, 0.0], [w_m, 0.0], [0.0, 13.4], [w_m, 13.4]], dtype=np.float64)
    H, _ = cv2.findHomography(corners_px, corners_m)
    H_inv = np.linalg.inv(H)

    def c2p(xm: float, ym: float) -> List[float]:
        v = H_inv @ np.array([xm, ym, 1.0], dtype=np.float64)
        return [round(float(v[0] / v[2]), 2), round(float(v[1] / v[2]), 2)]

    calib = [
        {"px": c2p(0.0, 0.0), "court_m": [0.0, 0.0]},
        {"px": c2p(w_m, 0.0), "court_m": [w_m, 0.0]},
        {"px": c2p(0.0, 6.7), "court_m": [0.0, 6.7]},
        {"px": c2p(w_m, 6.7), "court_m": [w_m, 6.7]},
        {"px": c2p(0.0, 13.4), "court_m": [0.0, 13.4]},
        {"px": c2p(w_m, 13.4), "court_m": [w_m, 13.4]},
    ]
    return {
        "calib_points": calib,
        "fallback_manual": fallback_manual,
        "video_width": vw,
        "video_height": vh,
        "fps": fps,
        "total_frames": total_frames,
        "best_frame_idx": best_frame_idx,
        "detection_score": round(float(best_score), 4),
    }


def adapt_calib_points_for_singles(
    calib_points: List[Dict[str, Any]],
    frame_bgr: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Snap outer 6.1m court points to inner 5.18m singles sidelines when painted alleys exist."""
    if len(calib_points) < 4:
        return list(calib_points)

    doubles_cal = calibrate_court(
        [
            {"px": p.get("px") or p.get("img_px"), "court_m": cm}
            for p, cm in zip(
                calib_points,
                [[0.0, 0.0], [6.1, 0.0], [0.0, 6.7], [6.1, 6.7], [0.0, 13.4], [6.1, 13.4]],
            )
        ],
        mode="doubles",
    )
    H = np.array(doubles_cal["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
    H_inv = np.linalg.inv(H)

    def _c2p(xm: float, ym: float) -> List[float]:
        v = H_inv @ np.array([xm, ym, 1.0], dtype=np.float64)
        return [round(float(v[0] / v[2]), 2), round(float(v[1] / v[2]), 2)]

    use_inner_lines = False
    if frame_bgr is not None and frame_bgr.size > 0:
        vh, vw = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
        wmask = ((gray > 148) & (tophat > 14)).astype(np.uint8)
        hits = 0
        tot = 0
        for xm in (0.46, 5.64):
            for ym in np.linspace(0.6, 12.8, 20):
                px, py = _c2p(xm, float(ym))
                ix, iy = int(round(px)), int(round(py))
                if 0 <= ix < vw and 0 <= iy < vh:
                    tot += 1
                    if np.any(wmask[max(0, iy - 3) : min(vh, iy + 4), max(0, ix - 3) : min(vw, ix + 4)] > 0):
                        hits += 1
        if tot > 0 and (hits / tot) >= 0.20:
            use_inner_lines = True

    w_singles = 5.18
    x_l = 0.46 if use_inner_lines else 0.0
    x_r = 5.64 if use_inner_lines else 6.1
    return [
        {"px": _c2p(x_l, 0.0), "court_m": [0.0, 0.0]},
        {"px": _c2p(x_r, 0.0), "court_m": [w_singles, 0.0]},
        {"px": _c2p(x_l, 6.7), "court_m": [0.0, 6.7]},
        {"px": _c2p(x_r, 6.7), "court_m": [w_singles, 6.7]},
        {"px": _c2p(x_l, 13.4), "court_m": [0.0, 13.4]},
        {"px": _c2p(x_r, 13.4), "court_m": [w_singles, 13.4]},
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate court homography using RANSAC.")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--calib", required=True, help="Calibration JSON path")
    parser.add_argument("--out", required=True, help="Output court JSON path")
    parser.add_argument("--img", default=None, help="Optional output court grid preview PNG")
    args = parser.parse_args()

    calib_raw = json.loads(pathlib.Path(args.calib).read_text(encoding="utf-8"))
    pts = calib_raw["calib_points"]
    mode = calib_raw.get("mode", "doubles")
    result = calibrate_court(pts, mode=mode)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    cap = cv2.VideoCapture(args.video)
    ok, frame = cap.read()
    cap.release()
    if ok:
        img_out = pathlib.Path(args.img) if args.img else out_path.with_suffix(".png")
        img_out.parent.mkdir(parents=True, exist_ok=True)
        grid_img = render_court_grid(frame, result)
        cv2.imwrite(str(img_out), grid_img)

    print(f"Calibrated {args.video}: reproj_error_m={result['reproj_error_m']}m")
    return 0


if __name__ == "__main__":
    sys.exit(main())

