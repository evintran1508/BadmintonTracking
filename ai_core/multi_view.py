from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

CAMERA_FAMILIES: Tuple[str, ...] = (
    "rear_broadcast",
    "rear_low_club",
    "oblique_corner",
    "side_net",
)


@dataclass(frozen=True)
class PlayAxisGeometry:
    """Dominant court play-axis estimated purely from observed player foot positions."""

    u_x: float
    u_y: float
    net_x: float
    net_y: float
    view_type: str  # "rear" | "oblique" | "side"
    half_span_px: float
    bh_ratio: float

    def signed_pos(self, x: float, y: float) -> float:
        return (float(x) - self.net_x) * self.u_x + (float(y) - self.net_y) * self.u_y

    def cross_pos(self, x: float, y: float) -> float:
        return -(float(x) - self.net_x) * self.u_y + (float(y) - self.net_y) * self.u_x

    def half_label(self, x: float, y: float) -> str:
        return "near" if self.signed_pos(x, y) >= 0.0 else "far"


def _det_foot_and_bh(det: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    b = det.get("bbox_px")
    bh = (float(b[3]) - float(b[1])) if (b and len(b) >= 4) else 0.0
    fp = det.get("foot_px")
    if fp and len(fp) >= 2:
        fx, fy = float(fp[0]), float(fp[1])
    elif b and len(b) >= 4:
        fx, fy = (float(b[0]) + float(b[2])) * 0.5, float(b[3])
    else:
        return None
    if bh <= 1.0:
        bh = 120.0
    return fx, fy, bh


def _is_seated_edge(det: Dict[str, Any], vw: int) -> bool:
    kp = det.get("keypoints")
    b = det.get("bbox_px")
    if not kp or len(kp) < 17 or not b or len(b) < 4:
        return False
    cx = (float(b[0]) + float(b[2])) * 0.5
    if vw > 0 and (0.16 * vw <= cx <= 0.84 * vw):
        return False
    sh_y = [float(kp[k][1]) for k in (5, 6) if len(kp[k]) >= 3 and float(kp[k][2]) >= 0.30]
    hp_y = [float(kp[k][1]) for k in (11, 12) if len(kp[k]) >= 3 and float(kp[k][2]) >= 0.30]
    ak_y = [float(kp[k][1]) for k in (15, 16) if len(kp[k]) >= 3 and float(kp[k][2]) >= 0.30]
    if not (sh_y and hp_y and ak_y):
        return False
    torso_h = max(1.0, (sum(hp_y) / len(hp_y)) - (sum(sh_y) / len(sh_y)))
    leg_dy = (sum(ak_y) / len(ak_y)) - (sum(hp_y) / len(hp_y))
    return leg_dy < 0.65 * torso_h


def suppress_static_spectators(
    raw_frames_dets: List[List[Dict[str, Any]]],
    vw: int,
    vh: int,
) -> List[List[Dict[str, Any]]]:
    """Remove motionless peripheral bench/background detections across multi-frame clips."""
    if len(raw_frames_dets) < 8 or vw <= 0 or vh <= 0:
        return raw_frames_dets

    non_empty = sum(1 for fd in raw_frames_dets if fd)
    if non_empty < 6:
        return raw_frames_dets

    tracklets: List[Dict[str, Any]] = []
    for fd in raw_frames_dets:
        for d in fd:
            if float(d.get("conf", 0.8)) < 0.14:
                continue
            info = _det_foot_and_bh(d)
            if info is None:
                continue
            fx, fy, bh = info
            if bh < vh * 0.075 or bh > vh * 0.54:
                continue
            matched = None
            best_dist = 1e9
            for tr in tracklets:
                rad = 0.32 * max(bh, tr["med_bh"])
                dist = math.hypot(fx - tr["cx"], fy - tr["cy"])
                if dist < rad and dist < best_dist:
                    best_dist = dist
                    matched = tr
            if matched is None:
                tracklets.append({"cx": fx, "cy": fy, "med_bh": bh, "xs": [fx], "ys": [fy], "bhs": [bh]})
            else:
                n = len(matched["xs"])
                matched["cx"] = (matched["cx"] * n + fx) / (n + 1)
                matched["cy"] = (matched["cy"] * n + fy) / (n + 1)
                matched["xs"].append(fx)
                matched["ys"].append(fy)
                matched["bhs"].append(bh)
                matched["med_bh"] = float(np.median(matched["bhs"]))

    if not tracklets:
        return raw_frames_dets

    active_bhs: List[float] = []
    for tr in tracklets:
        if len(tr["xs"]) >= 3:
            sx = float(np.percentile(tr["xs"], 90) - np.percentile(tr["xs"], 10))
            sy = float(np.percentile(tr["ys"], 90) - np.percentile(tr["ys"], 10))
            tr["span"] = math.hypot(sx, sy)
            if tr["span"] >= 0.40 * tr["med_bh"]:
                active_bhs.append(tr["med_bh"])
        else:
            tr["span"] = 0.0

    if len(active_bhs) < 2:
        return raw_frames_dets

    active_min_bh = min(active_bhs)
    min_occ = max(4, int(0.15 * non_empty))
    static_zones: List[Tuple[float, float, float]] = []
    for tr in tracklets:
        occ = len(tr["xs"])
        is_peripheral = tr["cx"] < 0.18 * vw or tr["cx"] > 0.82 * vw
        is_small_bg = tr["med_bh"] < 0.72 * active_min_bh
        if occ >= min_occ and tr["span"] < 0.15 * tr["med_bh"] and (is_peripheral or is_small_bg):
            static_zones.append((tr["cx"], tr["cy"], tr["med_bh"]))

    if not static_zones:
        return raw_frames_dets

    cleaned: List[List[Dict[str, Any]]] = []
    for fd in raw_frames_dets:
        kept: List[Dict[str, Any]] = []
        for d in fd:
            info = _det_foot_and_bh(d)
            if info is not None:
                fx, fy, _bh = info
                if any(math.hypot(fx - sx, fy - sy) < 0.18 * sbh for sx, sy, sbh in static_zones):
                    continue
            kept.append(d)
        cleaned.append(kept)
    return cleaned


def estimate_play_axis(
    raw_frames_dets: Sequence[Sequence[Dict[str, Any]]],
    vw: int = 0,
    vh: int = 0,
) -> PlayAxisGeometry:
    """Estimate court play-axis unit vector & net midpoint from observed player foot clouds."""
    pts: List[Tuple[float, float, float, float]] = []
    for fd in raw_frames_dets:
        for d in fd:
            conf = float(d.get("conf", 0.8))
            if conf < 0.15:
                continue
            info = _det_foot_and_bh(d)
            if info is None:
                continue
            fx, fy, bh = info
            if vh > 0 and (bh < vh * 0.08 or bh > vh * 0.54):
                continue
            if _is_seated_edge(d, vw):
                continue
            pts.append((fx, fy, bh, max(0.2, conf)))

    if len(pts) < 2:
        nx = vw * 0.5 if vw > 0 else 512.0
        ny = vh * 0.52 if vh > 0 else 300.0
        return PlayAxisGeometry(0.0, 1.0, nx, ny, "rear", max(60.0, vh * 0.18), 1.0)

    arr = np.array(pts, dtype=np.float64)
    xy = arr[:, :2]
    bhs = arr[:, 2]
    weights = arr[:, 3]

    mean_xy = np.average(xy, axis=0, weights=weights)
    centered = xy - mean_xy
    cov = (centered * weights[:, None]).T @ centered / max(1e-6, float(np.sum(weights)))
    eigvals, eigvecs = np.linalg.eigh(cov)
    prin = eigvecs[:, int(np.argmax(eigvals))]
    proj = centered @ prin

    # Initialize 2-means at 15th and 85th percentiles along the principal separation axis
    c0 = xy[int(np.argmin(np.abs(proj - np.percentile(proj, 15))))].copy()
    c1 = xy[int(np.argmin(np.abs(proj - np.percentile(proj, 85))))].copy()
    labels = np.zeros(len(xy), dtype=np.int32)
    for _ in range(10):
        d0 = np.sum((xy - c0) ** 2, axis=1)
        d1 = np.sum((xy - c1) ** 2, axis=1)
        labels = (d1 < d0).astype(np.int32)
        m0 = labels == 0
        m1 = labels == 1
        if not np.any(m0) or not np.any(m1):
            break
        c0 = np.average(xy[m0], axis=0, weights=weights[m0])
        c1 = np.average(xy[m1], axis=0, weights=weights[m1])

    m0 = labels == 0
    m1 = labels == 1
    if not np.any(m0) or not np.any(m1):
        nx = float(mean_xy[0])
        ny = float(mean_xy[1])
        return PlayAxisGeometry(0.0, 1.0, nx, ny, "rear", max(60.0, float(np.median(bhs))), 1.0)

    bh0 = float(np.median(bhs[m0]))
    bh1 = float(np.median(bhs[m1]))
    dx = float(c1[0] - c0[0])
    dy = float(c1[1] - c0[1])
    span = math.hypot(dx, dy)
    if span < 12.0:
        return PlayAxisGeometry(0.0, 1.0, float(mean_xy[0]), float(mean_xy[1]), "rear", max(60.0, max(bh0, bh1)), 1.0)

    # Canonical orientation: rear/oblique -> near player (larger y); side -> right player (larger x)
    if abs(dy) >= 0.42 * span:
        cA, cB = (c1, c0) if c1[1] >= c0[1] else (c0, c1)
    else:
        cA, cB = (c1, c0) if c1[0] >= c0[0] else (c0, c1)

    vx = float(cA[0] - cB[0])
    vy = float(cA[1] - cB[1])
    v_norm = max(1e-6, math.hypot(vx, vy))
    u_x = vx / v_norm
    u_y = vy / v_norm
    net_x = 0.5 * float(cA[0] + cB[0])
    net_y = 0.5 * float(cA[1] + cB[1])
    half_span = max(40.0, 0.5 * v_norm)
    bh_ratio = min(bh0, bh1) / max(1.0, max(bh0, bh1))

    if abs(u_y) >= 0.75:
        view_type = "rear"
    elif abs(u_x) >= 0.97 and abs(u_y) <= 0.24:
        view_type = "side"
    else:
        view_type = "oblique"

    return PlayAxisGeometry(
        u_x=round(u_x, 5),
        u_y=round(u_y, 5),
        net_x=round(net_x, 2),
        net_y=round(net_y, 2),
        view_type=view_type,
        half_span_px=round(half_span, 2),
        bh_ratio=round(bh_ratio, 4),
    )


def validate_auto_homography(
    H: Optional[np.ndarray],
    dims_m: Optional[Dict[str, float]],
    raw_frames_dets: List[List[Dict[str, Any]]],
    play_axis: PlayAxisGeometry,
    vw: int,
    vh: int,
    mode: str = "doubles",
) -> bool:
    """Reject hallucinated auto-detected rear-view homographies that clip real players."""
    if H is None or dims_m is None:
        return False
    if play_axis.view_type == "side":
        return False

    from ai_core.players import filter_court_player_detections, filter_image_player_detections

    non_empty = [fd for fd in raw_frames_dets if fd]
    if len(non_empty) < 5:
        return True
    step = max(1, len(non_empty) // 60)
    sampled = non_empty[::step][:60]

    n_opp_img = 0
    n_opp_court = 0
    kept_img_total = 0
    kept_court_total = 0
    half_a_img = 0
    half_b_img = 0
    half_a_court = 0
    half_b_court = 0

    for dets in sampled:
        f_img = filter_image_player_detections(dets, vh, vw, mode=mode, play_axis=play_axis)
        f_crt = filter_court_player_detections(dets, H, dims_m, vh, vw, mode=mode)
        kept_img_total += len(f_img)
        kept_court_total += len(f_crt)

        img_a = sum(1 for d in f_img if play_axis.signed_pos(d["foot_px"][0], d["foot_px"][1]) >= 0.0)
        img_b = len(f_img) - img_a
        crt_a = sum(1 for d in f_crt if float(d["foot_court_m"][1]) >= 6.7)
        crt_b = len(f_crt) - crt_a

        half_a_img += img_a
        half_b_img += img_b
        half_a_court += crt_a
        half_b_court += crt_b
        if img_a >= 1 and img_b >= 1:
            n_opp_img += 1
            if crt_a >= 1 and crt_b >= 1:
                n_opp_court += 1

    if n_opp_img >= 5:
        if (n_opp_court / n_opp_img) < 0.25:
            return False
        if (kept_court_total / max(1, kept_img_total)) < 0.52:
            return False
        if half_a_img >= 5 and (half_a_court / half_a_img) < 0.35:
            return False
        if half_b_img >= 5 and (half_b_court / half_b_img) < 0.35:
            return False
    return True


def build_pinhole_camera(
    family: str,
    rng: np.random.Generator,
    vw: int = 1024,
    vh: int = 576,
    deterministic_idx: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a 3D pinhole camera (K, R, cam_pos) for one of 4 BWF/club camera families."""
    sign = 1.0 if (rng.random() < 0.5 if deterministic_idx is None else (deterministic_idx % 2 == 0)) else -1.0
    if family == "rear_broadcast":
        az_deg = float(rng.uniform(-12.0, 12.0))
        dist_m = float(rng.uniform(13.5, 19.5))
        cam_z = float(rng.uniform(4.5, 9.2))
        vfov_deg = float(rng.uniform(33.0, 46.0))
    elif family == "rear_low_club":
        az_deg = float(rng.uniform(-18.0, 18.0))
        dist_m = float(rng.uniform(10.2, 14.2))
        cam_z = float(rng.uniform(1.45, 2.9))
        vfov_deg = float(rng.uniform(46.0, 62.0))
    elif family == "oblique_corner":
        az_deg = sign * float(rng.uniform(28.0, 66.0))
        dist_m = float(rng.uniform(10.0, 15.8))
        cam_z = float(rng.uniform(1.6, 4.0))
        vfov_deg = float(rng.uniform(44.0, 62.0))
    elif family == "side_net":
        az_deg = sign * float(rng.uniform(76.0, 104.0))
        dist_m = float(rng.uniform(8.2, 14.0))
        cam_z = float(rng.uniform(1.35, 3.3))
        vfov_deg = float(rng.uniform(48.0, 66.0))
    else:
        raise ValueError(f"Unknown camera family: {family}")

    target = np.array(
        [3.05 + float(rng.uniform(-0.25, 0.25)), 6.70 + float(rng.uniform(-0.35, 0.35)), float(rng.uniform(0.75, 1.05))],
        dtype=np.float64,
    )
    az = math.radians(az_deg)
    cam_pos = np.array(
        [3.05 + dist_m * math.sin(az), 6.70 + dist_m * math.cos(az), cam_z],
        dtype=np.float64,
    )

    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)  # image Y points downward
    R = np.stack([right, down, fwd], axis=0)

    fy = (vh * 0.5) / math.tan(math.radians(vfov_deg) * 0.5)
    K = np.array([[fy, 0.0, vw * 0.5], [0.0, fy, vh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, R, cam_pos


def project_world_points(
    pts_xyz: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    cam_pos: np.ndarray,
) -> np.ndarray:
    """Project (N, 3) world coordinates in meters to (N, 2) pixel coordinates."""
    rel = np.asarray(pts_xyz, dtype=np.float64) - cam_pos[None, :]
    cam = rel @ R.T
    z = np.maximum(0.25, cam[:, 2:3])
    uvw = (cam / z) @ K.T
    return uvw[:, :2]


def synthesize_3d_shuttle_points(
    from_m: Tuple[float, float],
    to_m: Tuple[float, float],
    flight_sec: float,
    is_overhead: bool,
    is_serve: bool,
    next_is_overhead: Optional[bool] = None,
    fps: float = 30.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, float, float]:
    """Synthesize label-free aerodynamic drag + gravity 3D shuttle flight with BWF net clearance."""
    gen = rng if rng is not None else np.random.default_rng(0)
    T = max(0.15, float(flight_sec))
    n_pts = max(6, int(round(T * fps)) + 1)
    ts = np.linspace(0.0, T, n_pts, dtype=np.float64)

    # Strike and receive heights depend ONLY on observed pose state (is_overhead/is_serve), NEVER shot label!
    if is_serve:
        z0 = float(gen.uniform(1.02, 1.18))
    elif is_overhead:
        z0 = float(gen.uniform(2.30, 2.80))
    else:
        z0 = float(gen.uniform(0.70, 1.50))

    if next_is_overhead is True:
        z1 = float(gen.uniform(2.20, 2.70))
    elif next_is_overhead is False:
        z1 = float(gen.uniform(0.70, 1.50))
    else:
        z1 = float(gen.uniform(0.40, 1.20))

    # Single universal aerodynamic shuttle drag model (zero class-specific parameter leakage!)
    tau_d = float(gen.uniform(0.50, 0.64))
    phi = (1.0 - np.exp(-ts / tau_d)) / max(1e-6, 1.0 - math.exp(-T / tau_d))
    xs = from_m[0] + (to_m[0] - from_m[0]) * phi
    ys = from_m[1] + (to_m[1] - from_m[1]) * phi

    tau_z = float(gen.uniform(0.60, 0.76))
    v_term = float(gen.uniform(6.0, 7.6))
    denom = tau_z * (1.0 - math.exp(-T / tau_z))
    vz0 = ((z1 - z0) + v_term * T) / max(1e-6, denom)
    zs = z0 + vz0 * tau_z * (1.0 - np.exp(-ts / tau_z)) - v_term * ts

    # Enforce physical net clearance at Y=6.7 with smooth sin(pi * t / T) bump
    if (from_m[1] < 6.7) != (to_m[1] < 6.7):
        idx_net = int(np.argmin(np.abs(ys - 6.7)))
        if zs[idx_net] < 1.58:
            t_frac = float(ts[idx_net] / T)
            sin_val = max(0.25, math.sin(math.pi * t_frac))
            bump = (1.58 - float(zs[idx_net])) / sin_val
            zs = zs + bump * np.sin(math.pi * ts / T)

    zs = np.maximum(0.05, zs)
    return np.stack([xs, ys, zs], axis=1), z0, z1
