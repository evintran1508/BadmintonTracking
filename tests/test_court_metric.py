from __future__ import annotations
import pathlib
import tempfile
import unittest

import cv2
import numpy as np

from ai_core.court_metric import (
    _BWF_LINES,
    auto_detect_metric_homography,
    mask_implausible_motion,
    validate_metric_homography,
)
from ai_core.multi_view import build_pinhole_camera, project_world_points

VW, VH = 1024, 576


def _render_court(family: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """synthetic_* unit-test image only: painted BWF court seen by a pinhole camera."""
    rng = np.random.default_rng(seed)
    K, R, cam = build_pinhole_camera(family, rng, VW, VH, deterministic_idx=0)
    img = np.full((VH, VW, 3), (45, 40, 38), dtype=np.uint8)

    def proj(pts_xy):
        pts = np.array([[x, y, 0.0] for x, y in pts_xy], dtype=np.float64)
        return np.round(project_world_points(pts, K, R, cam)).astype(np.int32)

    margin = 2.0
    mat = proj([(-margin, -margin), (6.1 + margin, -margin), (6.1 + margin, 13.4 + margin), (-margin, 13.4 + margin)])
    cv2.fillConvexPoly(img, mat, (60, 150, 40))
    for x1, y1, x2, y2, _fam in _BWF_LINES:
        a, b = proj([(x1, y1), (x2, y2)])
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (245, 245, 245), 3)
    return img, K, R, cam  # type: ignore[return-value]


class TestMetricCourt(unittest.TestCase):
    def _solve_and_measure(self, family: str, seed: int) -> float:
        img, K, R, cam = _render_court(family, seed)
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "synthetic_court.mp4"
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (VW, VH))
            for _ in range(40):
                vw.write(img)
            vw.release()
            res = auto_detect_metric_homography(path, 0, 40)
        self.assertIsNotNone(res, f"{family}: no homography found")
        H = np.array(res["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
        errs = []
        for gx in (1.0, 3.05, 5.0):
            for gy in (2.0, 6.7, 11.0):
                p = project_world_points(np.array([[gx, gy, 0.0]]), K, R, cam)[0]
                v = H @ np.array([p[0], p[1], 1.0])
                est = np.array([v[0] / v[2], v[1] / v[2]])
                # court is symmetric: accept any of the 4 symmetric placements
                cands = [np.array([gx, gy]), np.array([6.1 - gx, gy]), np.array([gx, 13.4 - gy]), np.array([6.1 - gx, 13.4 - gy])]
                errs.append(min(float(np.linalg.norm(est - c)) for c in cands))
        return float(np.mean(errs))

    def test_side_net_view_recovers_meters(self):
        self.assertLess(self._solve_and_measure("side_net", 3), 0.35)

    def test_oblique_view_recovers_meters(self):
        self.assertLess(self._solve_and_measure("oblique_corner", 5), 0.35)

    def test_no_court_returns_none(self):
        img = np.full((VH, VW, 3), (50, 60, 70), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "synthetic_blank.mp4"
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (VW, VH))
            for _ in range(20):
                vw.write(img)
            vw.release()
            self.assertIsNone(auto_detect_metric_homography(path, 0, 20))

    def test_validate_rejects_feet_outside_court(self):
        H = np.array([[0.01, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 1.0]])
        inside = [[{"foot_px": [300.0, 200.0]}, {"foot_px": [300.0, 600.0]}] for _ in range(10)]
        outside = [[{"foot_px": [3000.0, 200.0]}, {"foot_px": [3000.0, 600.0]}] for _ in range(10)]
        self.assertTrue(validate_metric_homography(H, inside)["ok"])
        self.assertFalse(validate_metric_homography(H, outside)["ok"])

    def test_validate_rejects_implausible_body_height(self):
        H = np.array([[0.01, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 1.0]])
        # Scale gives 0.01 m/px along image X; bbox height of 35px implies 0.35m (far below 1.3m).
        too_small = [
            [
                {"foot_px": [300.0, 200.0], "bbox_px": [285.0, 165.0, 315.0, 200.0]},
                {"foot_px": [300.0, 500.0], "bbox_px": [285.0, 465.0, 315.0, 500.0]},
            ]
            for _ in range(10)
        ]
        res = validate_metric_homography(H, too_small)
        self.assertFalse(res["ok"])
        self.assertAlmostEqual(res["implied_height_m"], 0.35, places=2)

    def test_mask_implausible_motion_drops_spike_without_clamping(self):
        fps = 30.0
        # Calm 2.0 m/s walk for 40 frames, then a 15.0 m/s jump spike at frame 40..45, then calm again.
        traj: list[tuple[float, float] | None] = []
        y = 2.0
        for i in range(70):
            if 40 <= i <= 45:
                y += 15.0 / fps
            else:
                y += 2.0 / fps
            traj.append((3.0, y))
        masked, dropped = mask_implausible_motion(traj, fps=fps, max_speed_mps=9.0, window_sec=0.20)
        self.assertGreater(dropped, 0)
        for i in range(40, 46):
            self.assertIsNone(masked[i])
        for i in range(0, 25):
            self.assertIsNotNone(masked[i])
            self.assertEqual(masked[i], traj[i])
        for i in range(55, 70):
            self.assertIsNotNone(masked[i])
            self.assertEqual(masked[i], traj[i])


if __name__ == "__main__":
    unittest.main()
