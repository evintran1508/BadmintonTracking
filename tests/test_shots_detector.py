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
    def test_evaluation_matches_overlapping_windows_and_counts_missed_smashes(self):
        predicted = [
            {"frame": 13, "player_id": "p1", "shot_type": "Smash"},
            {"frame": 8, "player_id": "p2", "shot_type": "Drive"},
        ]
        annotated = [
            {"frame": 10, "player_id": "p2", "shot_type": "Drive"},
            {"frame": 15, "player_id": "p1", "shot_type": "Smash"},
            {"frame": 25, "player_id": "p3", "shot_type": "Smash"},
        ]
        result = evaluate_shots(predicted, annotated, tol_frames=3)
        self.assertEqual(result["precision"], 1)
        self.assertEqual(result["smash_recall"], 0.5)
        self.assertEqual(result["player_accuracy_on_matched_hits"], 1)
        self.assertEqual(result["shot_type_confusion"], {"Drive": {"Drive": 1}, "Smash": {"Smash": 1}})
        self.assertIsNone(evaluate_shots(predicted, [])["precision"])
    def test_shuttle_track_without_any_players_is_not_a_rally(self):
        for n in (75, 125):
            shuttle = [{"visible": True, "x_px": 100, "y_px": 150 + abs(30 - i) * 4,
                        "conf": 0.8} for i in range(n)]
            players = [{"players": {}} for _ in shuttle]
            self.assertEqual(detect_shots_and_rallies(shuttle, players, np.eye(3), fps=25), ([], []))

    def test_fast_return_from_opposite_side_has_its_own_contact(self):
        frames = []
        for i in range(120):
            if 10 <= i <= 24:
                y = 320 - 10 * (i - 10)
            elif 24 < i <= 31:
                y = 180 + 20 * (i - 24)
            elif 31 < i <= 45:
                y = 320 - 10 * (i - 31)
            else:
                y = None
            frames.append({"x_px": 200 if y is not None else None, "y_px": y, "visible": y is not None, "conf": .9})
        players = [{"players": {
            "p1": {"bbox_px": [185, 300, 215, 350], "foot_court_m": [3, 10]},
            "p3": {"bbox_px": [185, 165, 215, 215], "foot_court_m": [3, 2]},
        }} for _ in frames]
        shots, _ = detect_shots_and_rallies(frames, players, np.diag([.02, .03, 1]), fps=25, frame_h=480)
        self.assertIn((24, "p3"), [(s["frame"], s["player_id"]) for s in shots])
        self.assertIn((31, "p1"), [(s["frame"], s["player_id"]) for s in shots])

    def test_apparent_speed_requires_observations_and_is_fps_invariant(self):
        from ai_core.shots import _estimate_shuttle_speed_kmh
        h = np.diag([0.01, 0.01, 1.0])
        for fps in (25, 30, 60):
            samples = [{"visible": True, "x_px": 100 + i * 600 / fps, "y_px": 200, "conf": 0.9}
                       for i in range(20)]
            args = (0, 15, (2, 2), (3, 12))
            speed, _, motion = _estimate_shuttle_speed_kmh(*args, samples, h, np.linalg.inv(h), fps)
            self.assertAlmostEqual(speed, 21.6)
            self.assertAlmostEqual(motion, 20)
            for sample in samples:
                sample["visible"] = False
            self.assertIsNone(_estimate_shuttle_speed_kmh(*args, samples, h, np.linalg.inv(h), fps)[0])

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
        # Tumbling net shot with slow arc (>0.65s) and loft must still classify as Net, not Clear/Lift
        self.assertEqual(
            _classify_shot_type(False, 42.0, (2.5, 8.8), (2.8, 5.1), early_dy_norm=-5.5, v_after_30=7.5, peak_rise_px=36.0, flight_sec=0.78, is_overhead=False),
            "Net",
        )
        # Soft/sliced overhead drop shot with moderate launch speed & slight arc must classify as Drop, not Clear/Smash
        self.assertEqual(
            _classify_shot_type(False, 76.0, (2.2, 11.6), (2.5, 4.9), early_dy_norm=-3.0, v_after_30=11.0, peak_rise_px=34.0, flight_sec=0.74, is_overhead=True),
            "Drop",
        )
        # Defensive underhand lob from the net to deep backcourt must classify as Lift
        self.assertEqual(
            _classify_shot_type(False, 62.0, (2.4, 8.5), (2.6, 1.4), early_dy_norm=-11.0, v_after_30=13.0, peak_rise_px=95.0, flight_sec=0.98, is_overhead=False),
            "Lift",
        )

    def test_nms_peak_alternating_team_subsplit_and_teleport_speed_rejection(self):
        from ai_core.court import calibrate_court
        from ai_core.shots import _estimate_shuttle_speed_kmh, detect_shots_and_rallies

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
        H_inv = np.linalg.inv(H)

        n = 230
        shuttle_frames = [{"i": i, "x_px": None, "y_px": None, "visible": False, "conf": 0.0} for i in range(n)]
        player_frames = []
        for i in range(n):
            player_frames.append(
                {
                    "i": i,
                    "players": {
                        "p1": {"bbox_px": [580.0, 430.0, 670.0, 610.0], "foot_px": [625.0, 610.0], "wrist_px": [640.0, 500.0], "foot_court_m": [3.0, 11.8]},
                        "p3": {"bbox_px": [600.0, 240.0, 670.0, 390.0], "foot_px": [635.0, 390.0], "wrist_px": [640.0, 260.0], "foot_court_m": [3.05, 2.2]},
                    },
                }
            )
        # Rally 1: p1 serves/lifts up (f=10..34), sharp overhead reversal Smash by p3 right at f=34 -> f=48
        for i in range(10, 35):
            t = i - 10
            shuttle_frames[i] = {"i": i, "x_px": 640.0, "y_px": 500.0 - t * 10.0, "visible": True, "conf": 0.9}
        for i in range(35, 49):
            t = i - 34
            shuttle_frames[i] = {"i": i, "x_px": 640.0, "y_px": 260.0 + t * 23.0, "visible": True, "conf": 0.9}

        # Dead 4s gap (>3.2s = 96f) then Rally 2 at f=180..215
        for i in range(180, 198):
            t = i - 180
            shuttle_frames[i] = {"i": i, "x_px": 640.0, "y_px": 500.0 - t * 12.0, "visible": True, "conf": 0.9}
        for i in range(198, 216):
            t = i - 197
            shuttle_frames[i] = {"i": i, "x_px": 640.0, "y_px": 296.0 + t * 12.0, "visible": True, "conf": 0.9}

        shots, rallies = detect_shots_and_rallies(shuttle_frames, player_frames, H, fps=30.0, frame_h=720)
        self.assertGreaterEqual(len(rallies), 2, f"Expected >=2 rallies across 4s gap, got {rallies}")
        smashes = [s for s in shots if s.get("shot_type") == "Smash"]
        self.assertTrue(any(33 <= s["frame"] <= 35 for s in smashes), f"Expected NMS Smash at f=34, got {shots}")
        for i in range(1, len(shots)):
            if shots[i]["rally_id"] == shots[i - 1]["rally_id"]:
                self.assertNotEqual(
                    shots[i]["player_id"] in ("p1", "p2"),
                    shots[i - 1]["player_id"] in ("p1", "p2"),
                    f"Same-team consecutive shot found in rally: {shots[i-1]} -> {shots[i]}",
                )

        # Teleport frame in flight must not yield a fake >300 km/h speed
        corrupt = [{"i": i, "x_px": 640.0, "y_px": 450.0 - i * 4.0, "visible": True, "conf": 0.9} for i in range(15)]
        corrupt[3] = {"i": 3, "x_px": 980.0, "y_px": 25.0, "visible": True, "conf": 0.6}
        spd, _, _ = _estimate_shuttle_speed_kmh(
            0, 12, (3.0, 10.5), (3.1, 3.0), corrupt, H, H_inv, fps=25.0, max_step_px=96.0
        )
        self.assertTrue(spd is None or spd < 150.0, f"Teleport speed was not rejected: {spd}")

    def test_near_to_far_flat_smash_and_side_switched_rally_attribution(self):
        import cv2
        import math

        img_pts = np.array([[450, 220], [830, 220], [260, 620], [1020, 620]], dtype=np.float32)
        court_pts = np.array([[0.0, 0.0], [6.1, 0.0], [0.0, 13.4], [6.1, 13.4]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(img_pts, court_pts)

        # After side switch: p1 (Team A) is on FAR court (y=2.2m), p3 (Team B) is on NEAR court (y=10.8m)
        player_frames = []
        shuttle_frames = [{"i": i, "x_px": None, "y_px": None, "visible": False, "conf": 0.0} for i in range(52)]
        for i in range(52):
            player_frames.append({
                "i": i,
                "players": {
                    "p1": {
                        "bbox_px": [615.0, 195.0, 665.0, 285.0],
                        "foot_px": [640.0, 285.0],
                        "wrist_px": [640.0, 230.0],
                        "foot_court_m": [3.05, 2.2],
                    },
                    "p3": {
                        "bbox_px": [595.0, 375.0, 685.0, 540.0],
                        "foot_px": [640.0, 540.0],
                        "wrist_px": [640.0, 395.0],
                        "foot_court_m": [3.05, 10.8],
                    },
                },
            })

        # f=0..25: Serve/clear from far p1 (640, 230) to near p3 (640, 395)
        for i in range(0, 26):
            t = i / 25.0
            sy = 230.0 - 45.0 * math.sin(math.pi * t) + (395.0 - 230.0) * t
            shuttle_frames[i] = {"i": i, "x_px": 640.0, "y_px": round(sy, 1), "visible": True, "conf": 0.9}

        # f=26..37: Overhead flat Smash from near p3 (640, 395) straight to far court (640, 255)
        for i in range(26, 38):
            t = (i - 25) / 12.0
            sy = 395.0 + (255.0 - 395.0) * t
            shuttle_frames[i] = {"i": i, "x_px": 640.0, "y_px": round(sy, 1), "visible": True, "conf": 0.9}

        shots, rallies = detect_shots_and_rallies(
            shuttle_frames,
            player_frames,
            H,
            fps=30.0,
            frame_h=720,
            player_teams={"p1": "A", "p3": "B"},
        )
        smashes = [s for s in shots if s.get("shot_type") == "Smash"]
        self.assertTrue(
            any(s["player_id"] == "p3" and 24 <= s["frame"] <= 27 for s in smashes),
            f"Expected near-to-far Smash by p3 near f=25..26, got {shots}",
        )
        self.assertTrue(rallies and rallies[-1]["winner_team"] == "B", f"Expected winner B, got {rallies}")


if __name__ == "__main__":
    unittest.main()
