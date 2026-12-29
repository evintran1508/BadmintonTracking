import json
import pathlib
import subprocess
import sys
import unittest


class TestCourtCalibration(unittest.TestCase):
    def test_scoped_auto_setup_prefers_early_frames_and_reuses_best_frame(self):
        from unittest.mock import patch
        import cv2
        import numpy as np
        from ai_core.court import auto_detect_court_points

        class Capture:
            next_index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return 1000 if prop == cv2.CAP_PROP_FRAME_COUNT else 30

            def set(self, prop, index):
                self.next_index = index

            def read(self):
                read_indices.append(self.next_index)
                self.next_index += 1
                return True, np.zeros((480, 640, 3), np.uint8)

            def release(self):
                pass

        read_indices = []
        frame_cache = {}
        corners = np.array([[190, 50], [430, 50], [80, 430], [560, 430]], np.float32)
        with patch("ai_core.court.cv2.VideoCapture", return_value=Capture()), \
                patch("ai_core.court.detect_court_corners_single_frame", return_value=corners), \
                patch("ai_core.court.score_court_corners", return_value=0.9):
            result = auto_detect_court_points(pathlib.Path("synthetic_scope.mp4"), custom_frames=[700],
                                              max_frames=120, frame_cache=frame_cache)
        self.assertEqual(read_indices, [0, 30, 90])
        self.assertEqual(result["best_frame_idx"], 0)
        self.assertIn(result["best_frame_idx"], frame_cache)
        self.assertFalse(result["fallback_manual"])

    def test_cli_court_calibration_on_dev_clips(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        out_dir = root / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        for clip_id in ("synthetic_dev_01", "synthetic_dev_02", "synthetic_dev_03"):
            video_path = root / "fixtures" / "clips" / f"{clip_id}.mp4"
            calib_path = root / "fixtures" / "labels" / f"{clip_id}.json"
            out_json = out_dir / f"court_{clip_id}.json"
            out_img = out_dir / f"court_grid_{clip_id}.png"

            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ai_core.court",
                    "--video",
                    str(video_path),
                    "--calib",
                    str(calib_path),
                    "--out",
                    str(out_json),
                    "--img",
                    str(out_img),
                ],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertTrue(out_json.exists())
            self.assertTrue(out_img.exists())

            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertLessEqual(data["reproj_error_m"], 0.25)
            self.assertEqual(len(data["homography_img_to_court"]), 9)

    def test_ransac_rejects_single_outlier(self):
        from ai_core.court import calibrate_court

        root = pathlib.Path(__file__).resolve().parent.parent
        calib = json.loads((root / "fixtures" / "labels" / "synthetic_dev_02.json").read_text(encoding="utf-8"))
        pts = list(calib["calib_points"]) + [{"px": [10.0, 10.0], "court_m": [3.05, 6.7]}]
        result = calibrate_court(pts, mode="doubles")
        self.assertLessEqual(result["reproj_error_m"], 0.25)

    def _build_intro_court_video(self, out_name: str, intro_frames: int, repeat_court: int = 1):
        import cv2
        import numpy as np

        root = pathlib.Path(__file__).resolve().parent.parent
        src_vid = root / "fixtures" / "clips" / "synthetic_dev_01.mp4"
        cap = cv2.VideoCapture(str(src_vid))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()

        test_dir = root / "out"
        test_dir.mkdir(parents=True, exist_ok=True)
        intro_vid = test_dir / out_name
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(intro_vid), fourcc, fps, (w, h))

        for _ in range(intro_frames):
            black = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.putText(black, "INTRO SEQUENCE", (w // 4, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.write(black)
        court_slice = frames[15:] if len(frames) > 15 else frames
        for _ in range(repeat_court):
            for f in court_slice:
                writer.write(f)
        writer.release()
        return intro_vid

    def test_multi_frame_auto_detect_skips_intro_frames(self):
        from ai_core.court import auto_detect_court_points, calibrate_court

        intro_vid = self._build_intro_court_video("test_intro_skip.mp4", intro_frames=15)
        res = auto_detect_court_points(intro_vid, mode="doubles")
        self.assertFalse(res["fallback_manual"], "Should not fallback to manual when court appears in later frames")
        self.assertGreaterEqual(res["best_frame_idx"], 15, "Should identify match frame at or after intro segment")
        self.assertGreater(res["detection_score"], 0.3, "Detection score should indicate strong court line support")

        cal = calibrate_court(res["calib_points"], mode="doubles")
        self.assertLessEqual(cal["reproj_error_m"], 0.25, f"Expected reproj_error_m <= 0.25m, got {cal['reproj_error_m']}")

    def test_auto_detect_skips_long_intro_and_finds_mid_video_court(self):
        from ai_core.court import auto_detect_court_points, calibrate_court

        # >300 black intro frames (past early 0..240 window), followed by ~90 court frames near the middle/end
        long_intro_vid = self._build_intro_court_video("test_long_intro_mid.mp4", intro_frames=320, repeat_court=3)
        res = auto_detect_court_points(long_intro_vid, mode="doubles")
        self.assertFalse(res["fallback_manual"], "Should detect court in mid/late portion even after a 320-frame intro")
        self.assertGreaterEqual(res["best_frame_idx"], 320, f"Expected best_frame_idx >= 320, got {res['best_frame_idx']}")
        self.assertGreater(res["detection_score"], 0.3)

        cal = calibrate_court(res["calib_points"], mode="doubles")
        self.assertLessEqual(cal["reproj_error_m"], 0.25, f"Expected reproj_error_m <= 0.25m, got {cal['reproj_error_m']}")

    def test_adapt_calib_points_for_singles_with_none_and_reference_frame(self):
        import cv2
        from ai_core.court import adapt_calib_points_for_singles, auto_detect_court_points, calibrate_court

        root = pathlib.Path(__file__).resolve().parent.parent
        doubles_pts = json.loads((root / "fixtures" / "labels" / "synthetic_dev_02.json").read_text(encoding="utf-8"))[
            "calib_points"
        ]
        adapted_none = adapt_calib_points_for_singles(doubles_pts, frame_bgr=None)
        self.assertEqual(len(adapted_none), 6)
        self.assertEqual({pt["court_m"][0] for pt in adapted_none}, {0.0, 5.18})
        cal_none = calibrate_court(adapted_none, mode="singles")
        self.assertLessEqual(cal_none["reproj_error_m"], 0.25)

        ref_vid = root / "fixtures" / "reference" / "reference_match.mp4"
        if ref_vid.exists():
            auto_res = auto_detect_court_points(str(ref_vid), mode="doubles")
            cap = cv2.VideoCapture(str(ref_vid))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(auto_res.get("best_frame_idx", 0)))
            ok, frame = cap.read()
            cap.release()
            self.assertTrue(ok and frame is not None)
            adapted_ref = adapt_calib_points_for_singles(auto_res["calib_points"], frame_bgr=frame)
            self.assertEqual(len(adapted_ref), 6)
            self.assertEqual({pt["court_m"][0] for pt in adapted_ref}, {0.0, 5.18})
            cal_ref = calibrate_court(adapted_ref, mode="singles")
            self.assertLessEqual(cal_ref["reproj_error_m"], 0.25)

    def test_score_and_detect_bwf_court_ignores_net_tape_and_keeps_symmetry(self):
        import cv2
        import numpy as np
        from ai_core.court import (
            auto_detect_court_points,
            detect_court_corners_single_frame,
            score_court_corners,
        )

        vw, vh = 854, 480
        frame = np.zeros((vh, vw, 3), dtype=np.uint8)
        frame[:, :] = (40, 25, 20)

        gt_corners = np.array([[276.0, 263.0], [590.0, 263.0], [188.0, 452.0], [674.0, 452.0]], dtype=np.float64)
        court_m = np.array([[0.0, 0.0], [6.1, 0.0], [0.0, 13.4], [6.1, 13.4]], dtype=np.float64)
        H, _ = cv2.findHomography(gt_corners, court_m)
        H_inv = np.linalg.inv(H)

        def c2p(xm: float, ym: float):
            v = H_inv @ np.array([xm, ym, 1.0], dtype=np.float64)
            return (int(round(v[0] / v[2])), int(round(v[1] / v[2])))

        mat_poly = np.array([c2p(-0.5, -0.5), c2p(6.6, -0.5), c2p(6.6, 13.9), c2p(-0.5, 13.9)], dtype=np.int32)
        cv2.fillConvexPoly(frame, mat_poly, (75, 135, 55))

        bwf_lines = [
            ((0.0, 0.0), (6.1, 0.0)),
            ((0.0, 13.4), (6.1, 13.4)),
            ((0.0, 0.0), (0.0, 13.4)),
            ((6.1, 0.0), (6.1, 13.4)),
            ((0.46, 0.0), (0.46, 13.4)),
            ((5.64, 0.0), (5.64, 13.4)),
            ((0.0, 0.76), (6.1, 0.76)),
            ((0.0, 12.64), (6.1, 12.64)),
            ((0.0, 4.72), (6.1, 4.72)),
            ((0.0, 8.68), (6.1, 8.68)),
            ((3.05, 0.0), (3.05, 4.72)),
            ((3.05, 8.68), (3.05, 13.4)),
        ]
        for (x1, y1), (x2, y2) in bwf_lines:
            cv2.line(frame, c2p(x1, y1), c2p(x2, y2), (245, 245, 245), 2)

        # Bright white net top tape above far baseline (simulating broadcast net occlusion)
        cv2.line(frame, (245, 240), (618, 240), (245, 245, 245), 3)

        true_sc = score_court_corners(gt_corners, frame, mode="doubles")
        net_shifted = np.array([[276.0, 240.0], [590.0, 240.0], [188.0, 452.0], [674.0, 452.0]], dtype=np.float64)
        skewed = np.array([[276.0, 240.0], [590.0, 240.0], [40.0, 465.0], [635.0, 370.0]], dtype=np.float64)
        self.assertGreater(true_sc, 0.85, f"Expected true BWF court score > 0.85, got {true_sc}")
        self.assertGreater(true_sc, score_court_corners(net_shifted, frame, mode="doubles"))
        self.assertGreater(true_sc, score_court_corners(skewed, frame, mode="doubles"))

        detected = detect_court_corners_single_frame(frame, mode="doubles")
        self.assertIsNotNone(detected)
        max_err = float(np.max(np.linalg.norm(detected - gt_corners, axis=1)))
        self.assertLessEqual(max_err, 4.0, f"Expected corner error <= 4.0px, got {max_err:.2f}px")

        root = pathlib.Path(__file__).resolve().parent.parent
        for clip_id in ("synthetic_dev_01", "synthetic_dev_02", "synthetic_dev_03"):
            auto_res = auto_detect_court_points(root / "fixtures" / "clips" / f"{clip_id}.mp4", mode="doubles")
            gt_lbl = json.loads((root / "fixtures" / "labels" / f"{clip_id}.json").read_text(encoding="utf-8"))["calib_points"]
            det4 = np.array([auto_res["calib_points"][i]["px"] for i in (0, 1, 4, 5)], dtype=np.float64)
            gt4 = np.array([gt_lbl[i]["px"] for i in (0, 1, 4, 5)], dtype=np.float64)
            clip_err = float(np.max(np.linalg.norm(det4 - gt4, axis=1)))
            self.assertLessEqual(clip_err, 5.0, f"{clip_id} auto_detect corner error {clip_err:.2f}px > 5.0px")

    def test_detect_cropped_low_angle_and_oblique_bwf_courts(self):
        import cv2
        import numpy as np
        from ai_core.court import detect_court_corners_single_frame

        bwf_lines = [
            ((0.0, 0.0), (6.1, 0.0)),
            ((0.0, 13.4), (6.1, 13.4)),
            ((0.0, 0.0), (0.0, 13.4)),
            ((6.1, 0.0), (6.1, 13.4)),
            ((0.46, 0.0), (0.46, 13.4)),
            ((5.64, 0.0), (5.64, 13.4)),
            ((0.0, 0.76), (6.1, 0.76)),
            ((0.0, 12.64), (6.1, 12.64)),
            ((0.0, 4.72), (6.1, 4.72)),
            ((0.0, 8.68), (6.1, 8.68)),
            ((3.05, 0.0), (3.05, 4.72)),
            ((3.05, 8.68), (3.05, 13.4)),
        ]

        # 1. Low-angle court where near baseline (13.4m) is below the 480p frame (8.68m is lowest visible line)
        vw, vh = 854, 480
        low_corners = np.array([[180.0, 290.0], [640.0, 290.0], [40.0, 565.0], [790.0, 565.0]], dtype=np.float64)
        court_m = np.array([[0.0, 0.0], [6.1, 0.0], [0.0, 13.4], [6.1, 13.4]], dtype=np.float64)
        H_low, _ = cv2.findHomography(low_corners, court_m)
        Hi_low = np.linalg.inv(H_low)
        fr_low = np.full((vh, vw, 3), (40, 25, 20), dtype=np.uint8)
        def p_low(xm, ym):
            v = Hi_low @ np.array([xm, ym, 1.0])
            return (int(round(v[0] / v[2])), int(round(v[1] / v[2])))
        cv2.fillConvexPoly(fr_low, np.array([p_low(-0.5, -0.5), p_low(6.6, -0.5), p_low(6.6, 13.9), p_low(-0.5, 13.9)], np.int32), (75, 135, 55))
        for (x1, y1), (x2, y2) in bwf_lines:
            cv2.line(fr_low, p_low(x1, y1), p_low(x2, y2), (245, 245, 245), 2)
        det_low = detect_court_corners_single_frame(fr_low, mode="doubles")
        self.assertIsNotNone(det_low)
        self.assertLessEqual(float(np.max(np.linalg.norm(det_low[:2] - low_corners[:2], axis=1))), 8.0)

        # 2. Oblique corner-camera court (both sidelines slope negatively toward upper-right vanishing point)
        vw2, vh2 = 1024, 576
        obl_corners = np.array([[665.0, 314.0], [1020.0, 340.0], [-40.0, 405.0], [520.0, 820.0]], dtype=np.float64)
        H_obl, _ = cv2.findHomography(obl_corners, court_m)
        Hi_obl = np.linalg.inv(H_obl)
        fr_obl = np.full((vh2, vw2, 3), (40, 35, 30), dtype=np.uint8)
        def p_obl(xm, ym):
            v = Hi_obl @ np.array([xm, ym, 1.0])
            return (int(round(v[0] / v[2])), int(round(v[1] / v[2])))
        cv2.fillConvexPoly(fr_obl, np.array([p_obl(-0.5, -0.5), p_obl(6.6, -0.5), p_obl(6.6, 13.9), p_obl(-0.5, 13.9)], np.int32), (75, 135, 55))
        for (x1, y1), (x2, y2) in bwf_lines:
            cv2.line(fr_obl, p_obl(x1, y1), p_obl(x2, y2), (245, 245, 245), 2)
        det_obl = detect_court_corners_single_frame(fr_obl, mode="doubles")
        self.assertIsNotNone(det_obl)
        self.assertLessEqual(float(np.max(np.linalg.norm(det_obl[:2] - obl_corners[:2], axis=1))), 8.0)


if __name__ == "__main__":
    unittest.main()

