import json
import pathlib
import unittest
import numpy as np
from ai_core.court import calibrate_court
from ai_core.players import track_players_in_video
from ai_core.shots import detect_shots_and_rallies, evaluate_shots
from ai_core.shuttle import track_shuttle_in_video
from tests.synthetic_helpers import detect_synthetic_players, detect_synthetic_shuttle


class TestShotsDetector(unittest.TestCase):
    def test_unit_shots_precision_recall_and_no_clamping(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        vid = root / "fixtures" / "clips" / "synthetic_dev_02.mp4"
        calib = json.loads((root / "fixtures" / "labels" / "synthetic_dev_02.json").read_text(encoding="utf-8"))
        court_meta = calibrate_court(calib["calib_points"], mode=calib["mode"])
        H = np.array(court_meta["homography_img_to_court"], dtype=np.float64).reshape(3, 3)

        sh_res = track_shuttle_in_video(vid, calib, detector_fn=detect_synthetic_shuttle)
        pl_res = track_players_in_video(vid, calib, detector_fn=detect_synthetic_players)
        shots, rallies = detect_shots_and_rallies(sh_res["frames"], pl_res["frames"], H, fps=sh_res["fps"])
        metrics = evaluate_shots(shots, calib.get("gt_shots", []))

        self.assertGreaterEqual(metrics["precision"], 0.80)
        self.assertGreaterEqual(metrics["recall"], 0.80)
        self.assertGreaterEqual(len(rallies), 1)

        for s in shots:
            if s["speed_kmh"] is not None:
                self.assertGreaterEqual(s["speed_kmh"], 10.0)
                self.assertLessEqual(s["speed_kmh"], 450.0)
            self.assertGreaterEqual(s["speed_confidence"], 0.0)
            self.assertLessEqual(s["speed_confidence"], 1.0)

    def test_smash_velocity_surge_same_dy_and_no_dead_ball_parallax_spike(self):
        from ai_core.court import calibrate_court
        from ai_core.shots import detect_shots_and_rallies

        calib_pts = [
            {"px": [450.0, 340.0], "court_m": [0.0, 0.0]},
            {"px": [830.0, 340.0], "court_m": [6.1, 0.0]},
            {"px": [385.0, 442.0], "court_m": [0.0, 6.7]},
            {"px": [895.0, 442.0], "court_m": [6.1, 6.7]},
            {"px": [244.0, 650.0], "court_m": [0.0, 13.4]},
            {"px": [1040.0, 650.0], "court_m": [6.1, 13.4]},
        ]
        court_meta = calibrate_court(calib_pts, mode="doubles")
        H = np.array(court_meta["homography_img_to_court"], dtype=np.float64).reshape(3, 3)

        # Build 150 frames at 30fps (>120 real-clip branch):
        # Frames 10..29: falling lob toward Team B player p3 (x=640, y: 120 -> 260, dy=+7px/frame)
        # Frames 30..46: p3 Jump Smashes downward toward near court (y: 260 -> 580, dy=+20px/frame, SAME positive dy!)
        # Frames 47..110: silent gap (>1.6s = 48 frames), then frames 115..135: dead shuttle rolls 1px on floor near p1 (2.5m away)
        shuttle_frames = []
        player_frames = []
        for i in range(150):
            p_map = {
                "p1": {"bbox_px": [350.0, 430.0, 430.0, 610.0], "foot_px": [390.0, 610.0], "wrist_px": [390.0, 470.0], "foot_court_m": [1.8, 11.8]},
                "p2": {"bbox_px": [720.0, 400.0, 800.0, 580.0], "foot_px": [760.0, 580.0], "wrist_px": [760.0, 450.0], "foot_court_m": [4.3, 10.5]},
                "p3": {"bbox_px": [600.0, 240.0, 670.0, 390.0], "foot_px": [635.0, 390.0], "wrist_px": [640.0, 260.0], "foot_court_m": [3.05, 2.2]},
                "p4": {"bbox_px": [480.0, 245.0, 550.0, 390.0], "foot_px": [515.0, 390.0], "wrist_px": [515.0, 280.0], "foot_court_m": [1.5, 2.2]},
            }
            player_frames.append({"i": i, "players": p_map})
            if 10 <= i < 30:
                t = i - 10
                shuttle_frames.append({"i": i, "x_px": 640.0, "y_px": 120.0 + t * 7.0, "visible": True, "conf": 0.9})
            elif 30 <= i <= 46:
                t = i - 30
                shuttle_frames.append({"i": i, "x_px": 640.0 + t * 5.0, "y_px": 260.0 + t * 20.0, "visible": True, "conf": 0.9})
            elif 115 <= i <= 135:
                t = i - 115
                # Dead shuttle barely rolling on floor far from p1's feet (must NOT produce fake >80kmh Smash)
                shuttle_frames.append({"i": i, "x_px": 550.0 + t * 0.4, "y_px": 540.0 + (1.0 if i % 4 == 0 else -1.0), "visible": True, "conf": 0.7})
            else:
                shuttle_frames.append({"i": i, "x_px": None, "y_px": None, "visible": False, "conf": 0.0})

        shots, _ = detect_shots_and_rallies(shuttle_frames, player_frames, H, fps=30.0)
        smash_shots = [s for s in shots if s.get("shot_type") == "Smash"]
        self.assertTrue(
            any(26 <= s["frame"] <= 34 for s in smash_shots),
            f"Expected Jump Smash around frame 30 even when dy keeps positive downward sign, got shots={shots}",
        )
        fake_dead_smashes = [s for s in smash_shots if s["frame"] >= 100]
        self.assertEqual(fake_dead_smashes, [], f"Dead ball should not trigger Smash: {fake_dead_smashes}")

    def test_clear_net_and_drop_classification(self):
        from ai_core.shots import _classify_shot_type

        self.assertEqual(
            _classify_shot_type(False, 55.0, (2.0, 10.5), (2.2, 1.0), early_dy_norm=-14.0, v_after_30=16.0, peak_rise_px=120.0, flight_sec=0.95, is_overhead=True),
            "Clear",
        )
        self.assertEqual(
            _classify_shot_type(False, 32.0, (2.0, 5.8), (2.2, 7.6), early_dy_norm=-2.0, v_after_30=6.0, peak_rise_px=12.0, flight_sec=0.45, is_overhead=False),
            "Net",
        )
        self.assertEqual(
            _classify_shot_type(False, 48.0, (1.5, 11.2), (1.8, 5.4), early_dy_norm=4.0, v_after_30=8.0, peak_rise_px=4.0, flight_sec=0.65, is_overhead=True),
            "Drop",
        )


if __name__ == "__main__":
    unittest.main()
