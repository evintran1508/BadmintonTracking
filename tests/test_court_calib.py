import json
import pathlib
import subprocess
import sys
import unittest


class TestCourtCalibration(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

