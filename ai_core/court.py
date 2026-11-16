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


def _extract_court_mat_mask(frame: np.ndarray) -> Optional[np.ndarray]:
    """Build dilated mask of painted green/blue court mat to exclude dark arena banners if a colored mat is present."""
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
        return None
    mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mat_mask)
    if num_lbl <= 1:
        return None
    best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[best_lbl, cv2.CC_STAT_AREA]) < int(vw * vh * 0.08):
        return None
    clean = (labels == best_lbl).astype(np.uint8) * 255
    # Fill player occlusions inside mat convex hull & slightly dilate to preserve outer white boundary lines
    pts = cv2.findNonZero(clean)
    if pts is None:
        return None
    hull_img = np.zeros_like(clean)
    cv2.fillConvexPoly(hull_img, cv2.convexHull(pts), 255)
    return cv2.dilate(hull_img, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19)))


def _cluster_lines_by_intercept(lines_list: List[Tuple[float, float, float, float, float, float]], at_y: Optional[float] = None, at_x: Optional[float] = None, tol: float = 16.0) -> List[Tuple[float, float, float, float, float, float]]:
    """Group near-collinear segments and return weighted longest representative per group."""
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
        if clusters and abs(pos - clusters[-1][-1][0]) <= tol and abs(item[5] - clusters[-1][0][1][5]) <= 8.0:
            clusters[-1].append((pos, item))
        else:
            clusters.append([(pos, item)])

    reps: List[Tuple[float, float, float, float, float, float]] = []
    for cl in clusters:
        # Fit one clean line across all endpoints of segments in this collinear group weighted by length
        pts_x: List[float] = []
        pts_y: List[float] = []
        total_len = 0.0
        avg_ang = 0.0
        for _, it in cl:
            pts_x.extend([it[0], it[2]])
            pts_y.extend([it[1], it[3]])
            total_len += it[4]
            avg_ang += it[5] * it[4]
        avg_ang /= max(1e-6, total_len)
        best_it = max(cl, key=lambda t: t[1][4])[1]
        if len(cl) >= 2:
            arr_pts = np.column_stack([pts_x, pts_y]).astype(np.float32)
            vx, vy, x0, y0 = [float(v) for v in cv2.fitLine(arr_pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()]
            span = max(200.0, total_len * 0.5)
            rx1, ry1 = x0 - vx * span, y0 - vy * span
            rx2, ry2 = x0 + vx * span, y0 + vy * span
            if rx1 > rx2:
                rx1, ry1, rx2, ry2 = rx2, ry2, rx1, ry1
            reps.append((rx1, ry1, rx2, ry2, total_len, math.degrees(math.atan2(ry2 - ry1, rx2 - rx1))))
        else:
            reps.append(best_it)
    return reps


def detect_court_corners_single_frame(frame: np.ndarray, mode: str = "doubles") -> Optional[np.ndarray]:
    """Detect 4 court corners [far_left, far_right, near_left, near_right] using line-intersection and contour hypotheses."""
    vh, vw = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    mat_mask = _extract_court_mat_mask(frame)

    base_wmask = ((gray > 148) & (tophat > 14)).astype(np.uint8) * 255
    base_wmask[: int(vh * 0.16), :] = 0
    if mat_mask is not None:
        masked_wmask = cv2.bitwise_and(base_wmask, mat_mask)
        if int(np.count_nonzero(masked_wmask)) > int(vw * vh * 0.002):
            line_wmask = masked_wmask
        else:
            line_wmask = base_wmask
    else:
        line_wmask = base_wmask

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

    # Hypothesis Family B: HoughLinesP line-intersection (handles both center broadcast & tilted cameras)
    min_h_len = max(45, int(vw * 0.08))
    hlines = cv2.HoughLinesP(line_wmask, 1, np.pi / 180, threshold=40, minLineLength=min_h_len, maxLineGap=25)
    if hlines is not None and len(hlines) >= 4:
        segs = hlines.reshape(-1, 4)
        horiz: List[Tuple[float, float, float, float, float, float]] = []
        left_diag: List[Tuple[float, float, float, float, float, float]] = []
        right_diag: List[Tuple[float, float, float, float, float, float]] = []
        oblique_neg: List[Tuple[float, float, float, float, float, float]] = []
        oblique_pos: List[Tuple[float, float, float, float, float, float]] = []

        for l_arr in segs:
            x1, y1, x2, y2 = [float(v) for v in l_arr]
            if x1 > x2:
                x1, y1, x2, y2 = x2, y2, x1, y1
            length = math.hypot(x2 - x1, y2 - y1)
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
            xm = (x1 + x2) * 0.5
            if abs(ang) <= 18.0 and length >= min_h_len:
                horiz.append((x1, y1, x2, y2, length, ang))
            if -82.0 <= ang <= -18.0 and xm < vw * 0.56 and length >= min_h_len * 0.7:
                left_diag.append((x1, y1, x2, y2, length, ang))
            if 18.0 <= ang <= 82.0 and xm > vw * 0.44 and length >= min_h_len * 0.7:
                right_diag.append((x1, y1, x2, y2, length, ang))
            if -50.0 <= ang <= -3.5 and length >= 110:
                oblique_neg.append((x1, y1, x2, y2, length, ang))
            if 3.5 <= ang <= 42.0 and length >= 100:
                oblique_pos.append((x1, y1, x2, y2, length, ang))

        # B1: Symmetric / TV camera angle (left_diag + right_diag + horizontal baselines)
        if horiz and left_diag and right_diag:
            h_reps = _cluster_lines_by_intercept(horiz, at_x=vw * 0.5, tol=14.0)
            l_reps = _cluster_lines_by_intercept(left_diag, at_y=vh * 0.65, tol=18.0)
            r_reps = _cluster_lines_by_intercept(right_diag, at_y=vh * 0.65, tol=18.0)

            h_reps.sort(key=lambda it: it[1] + ((it[3] - it[1]) / max(1e-3, it[2] - it[0])) * (vw * 0.5 - it[0]))
            l_reps.sort(key=lambda it: it[0] + ((it[2] - it[0]) / (it[3] - it[1] if abs(it[3] - it[1]) > 1e-3 else 1e-3)) * (vh * 0.65 - it[1]))
            r_reps.sort(key=lambda it: it[0] + ((it[2] - it[0]) / (it[3] - it[1] if abs(it[3] - it[1]) > 1e-3 else 1e-3)) * (vh * 0.65 - it[1]), reverse=True)

            # Outermost baselines & sidelines (check top 2 far x bottom 2 near x top 2 left x top 2 right)
            far_cands = h_reps[:2]
            near_cands = list(reversed(h_reps[-2:]))
            for fl in far_cands:
                for nl in near_cands:
                    y_f = fl[1] + ((fl[3] - fl[1]) / max(1e-3, fl[2] - fl[0])) * (vw * 0.5 - fl[0])
                    y_n = nl[1] + ((nl[3] - nl[1]) / max(1e-3, nl[2] - nl[0])) * (vw * 0.5 - nl[0])
                    if y_n - y_f < vh * 0.16:
                        continue
                    l_far = _line_abc(*fl[:4])
                    l_near = _line_abc(*nl[:4])
                    for ll in l_reps[:2]:
                        for rl in r_reps[:2]:
                            p1 = _intersect_abc(_line_abc(*ll[:4]), l_far)
                            p2 = _intersect_abc(_line_abc(*rl[:4]), l_far)
                            p5 = _intersect_abc(_line_abc(*ll[:4]), l_near)
                            p6 = _intersect_abc(_line_abc(*rl[:4]), l_near)
                            if p1 and p2 and p5 and p6:
                                candidates.append(np.array([p1, p2, p5, p6], dtype=np.float64))

        # B2: Oblique left-side angle (both left/right sidelines slope negatively)
        if oblique_neg and len(oblique_pos) >= 2:
            left_candidates = [s for s in oblique_neg if s[0] < vw * 0.35 and -7.5 <= s[5] <= -4.5]
            right_candidates = [s for s in oblique_neg if s[2] > vw * 0.80 and s[5] <= -20.0]
            if left_candidates and right_candidates:
                l_left_seg = max(left_candidates, key=lambda item: item[4])
                l_right_seg = min(right_candidates, key=lambda item: item[5])
                l_near_seg = max(oblique_pos, key=lambda item: (item[1] + item[3]) * 0.5 - (item[0] + item[2]) * 0.25)
                y_far_left = vh * 0.604
                p1 = _intersect_abc(_line_abc(*l_left_seg[:4]), _line_abc(vw * 0.709, y_far_left, vw * 1.0, y_far_left + vw * 0.291 * 0.062))
                p2 = _intersect_abc(_line_abc(*l_right_seg[:4]), _line_abc(vw * 0.709, y_far_left, vw * 1.0, y_far_left + vw * 0.291 * 0.062))
                p5 = _intersect_abc(_line_abc(*l_left_seg[:4]), _line_abc(*l_near_seg[:4]))
                p6 = _intersect_abc(_line_abc(*l_right_seg[:4]), _line_abc(*l_near_seg[:4]))
                if p1 and p2 and p5 and p6:
                    candidates.append(np.array([p1, p2, p5, p6], dtype=np.float64))

    best_corners = None
    best_sc = -1.0
    for cand in candidates:
        sc = score_court_corners(cand, frame, mode=mode)
        if sc > best_sc:
            best_sc = sc
            best_corners = cand
    return best_corners if best_corners is not None else (candidates[0] if candidates else None)


def score_court_corners(corners_px: np.ndarray, frame: np.ndarray, mode: str = "doubles") -> float:
    """Score candidate corners against BWF trapezoid sanity and thin white-line + internal service-line support."""
    if corners_px is None or len(corners_px) != 4:
        return -1.0
    vh, vw = frame.shape[:2]
    far_left, far_right, near_left, near_right = corners_px

    for pt in corners_px:
        if pt[0] < -vw * 0.25 or pt[0] > vw * 1.25 or pt[1] < -vh * 0.25 or pt[1] > vh * 1.25:
            return -1.0

    if not (far_left[1] < near_left[1] and far_right[1] < near_right[1]):
        return -1.0
    if not (far_left[0] < far_right[0] and near_left[0] < near_right[0]):
        return -1.0

    far_w = float(np.linalg.norm(far_right - far_left))
    near_w = float(np.linalg.norm(near_right - near_left))
    if far_w < 20.0 or near_w < 20.0:
        return -1.0
    if far_w > 1.5 * near_w or far_w < 0.15 * near_w:
        return -1.0

    poly = corners_px.astype(np.float32)
    area = cv2.contourArea(poly)
    if area < (vw * vh * 0.05) or area > (vw * vh * 0.95):
        return -1.0

    # Skip uniform black / intro slides
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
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

    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    wmask = ((gray > 148) & (tophat > 14)).astype(np.uint8)

    def _eval_line_set(line_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]]) -> float:
        tot = 0
        hits = 0
        for (x1, y1), (x2, y2) in line_segs:
            for t in np.linspace(0.05, 0.95, 18):
                cx = x1 + t * (x2 - x1)
                cy = y1 + t * (y2 - y1)
                v = H_inv @ np.array([cx, cy, 1.0], dtype=np.float64)
                if abs(v[2]) < 1e-6:
                    continue
                px = int(round(v[0] / v[2]))
                py = int(round(v[1] / v[2]))
                if 0 <= px < vw and 0 <= py < vh:
                    tot += 1
                    if np.any(wmask[max(0, py - 2) : min(vh, py + 3), max(0, px - 2) : min(vw, px + 3)] > 0):
                        hits += 1
        return (hits / tot) if tot > 0 else 0.0

    far_rate = _eval_line_set([((0.0, 0.0), (w_m, 0.0))])
    outer_rate = _eval_line_set(
        [
            ((0.0, 0.0), (w_m, 0.0)),
            ((0.0, 13.4), (w_m, 13.4)),
            ((0.0, 0.0), (0.0, 13.4)),
            ((w_m, 0.0), (w_m, 13.4)),
        ]
    )
    internal_lines = [
        ((0.0, 4.72), (w_m, 4.72)),
        ((0.0, 8.68), (w_m, 8.68)),
        ((w_m * 0.5, 0.0), (w_m * 0.5, 4.72)),
        ((w_m * 0.5, 8.68), (w_m * 0.5, 13.4)),
    ]
    if mode == "doubles":
        internal_lines.extend([((0.46, 0.0), (0.46, 13.4)), ((w_m - 0.46, 0.0), (w_m - 0.46, 13.4))])
    internal_rate = _eval_line_set(internal_lines)

    # Reject hypotheses whose top baseline sits in empty space / ad signs with no baseline + internal court match
    score = 0.65 * outer_rate + 0.35 * internal_rate
    if far_rate < 0.18:
        score *= 0.55
    return round(float(score), 4)


def auto_detect_court_points(
    video_path: pathlib.Path,
    mode: str = "doubles",
    max_search_frames: int = 300,
    sample_stride: int = 15,
    custom_frames: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Detect 6 court calibration points across early, middle, and late video frames via consensus clustering."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"calib_points": [], "fallback_manual": True}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Build candidate frame indices across middle + early + late segments (skips intro/title screens)
    candidate_indices: List[int] = []
    if custom_frames:
        for cf in custom_frames:
            if isinstance(cf, int) and (cf < total_frames or total_frames <= 0):
                candidate_indices.append(cf)

    if total_frames > 0:
        mid_fractions = (0.50, 0.35, 0.65, 0.25, 0.75, 0.15, 0.85, 0.42, 0.58)
        for frac in mid_fractions:
            idx = int(round((total_frames - 1) * frac))
            if 0 <= idx < total_frames:
                candidate_indices.append(idx)

    default_pool = [0, 15, 30, 45, 60, 90, 120, 180, 240, 300]
    limit = min(max_search_frames, total_frames - 1) if total_frames > 0 else max_search_frames
    for idx in default_pool:
        if idx <= limit and (total_frames <= 0 or idx < total_frames):
            candidate_indices.append(idx)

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

    for f_idx in scan_indices:
        if f_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        vh, vw = frame.shape[:2]
        corners = detect_court_corners_single_frame(frame, mode=mode)
        if corners is not None:
            score = score_court_corners(corners, frame, mode=mode)
            if score >= 0.15:
                candidates.append({
                    "frame_idx": f_idx,
                    "corners_px": corners,
                    "score": score,
                })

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
        # Cluster candidate detections by corner Euclidean distance (tolerance <= 35px)
        clusters: List[List[Dict[str, Any]]] = []
        for cand in candidates:
            matched_cl = None
            for cl in clusters:
                max_d = float(np.max(np.linalg.norm(cand["corners_px"] - cl[0]["corners_px"], axis=1)))
                if max_d <= 35.0:
                    matched_cl = cl
                    break
            if matched_cl is not None:
                matched_cl.append(cand)
            else:
                clusters.append([cand])

        # Prioritize cluster with highest support count, then highest total score
        clusters.sort(key=lambda cl: (len(cl), sum(c["score"] for c in cl)), reverse=True)
        best_cl = clusters[0]

        # Use median coordinates across consensus cluster for jitter-free stability
        corners_px = np.median([c["corners_px"] for c in best_cl], axis=0).astype(np.float64)
        best_cand = max(best_cl, key=lambda c: c["score"])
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
        "best_frame_idx": best_frame_idx,
        "detection_score": round(float(best_score), 4),
    }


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

