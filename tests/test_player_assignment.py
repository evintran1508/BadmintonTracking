import json
import pathlib
import subprocess
import unittest
import numpy as np
from ai_core.players import assign_and_stitch_tracks, track_players_in_video
from tests.synthetic_helpers import detect_synthetic_players


class TestPlayerAssignmentAndStitching(unittest.TestCase):
    def test_assigns_identity_on_anchor_and_tracks_in_both_directions(self):
        H = np.eye(3, dtype=np.float64)
        frames = []
        for idx in range(18):
            frames.append([
                {"raw_track_id": 1, "foot_court_m": [1.5 + idx * 0.2, 10.0], "foot_px": [1.5 + idx * 0.2, 10.0]},
                {"raw_track_id": 2, "foot_court_m": [4.5 - idx * 0.2, 10.6], "foot_px": [4.5 - idx * 0.2, 10.6]},
            ])
        anchor = 16
        initial_players = [
            {"id": f"p{idx + 1}", "team": "A", "click_px": det["foot_px"]}
            for idx, det in enumerate(frames[anchor])
        ]

        assigned, _ = assign_and_stitch_tracks(frames, initial_players, H, anchor_index=anchor)

        self.assertEqual([frame["p1"]["raw_track_id"] for frame in assigned], [1] * len(frames))
        self.assertEqual([frame["p2"]["raw_track_id"] for frame in assigned], [2] * len(frames))

    def test_ui_player_assignment_playwright(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        res = subprocess.run(
            ["node", "tests/verify_m1_ui.mjs", "--assign-only"],
            cwd=root / "frontend",
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
        self.assertIn("ASSIGN_UI_OK: assigned=4", res.stdout)
        self.assertTrue((root / "out" / "assign_ui_390x844.png").exists())

    def test_stitch_fragmented_tracks_under_2_switches(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        for clip_id in ("synthetic_dev_02", "synthetic_dev_03"):
            video_path = root / "fixtures" / "clips" / f"{clip_id}.mp4"
            calib = json.loads((root / "fixtures" / "labels" / f"{clip_id}.json").read_text(encoding="utf-8"))
            data = track_players_in_video(video_path, calib, detector_fn=detect_synthetic_players)
            self.assertLessEqual(data["id_switches"], 2)

        H = np.eye(3, dtype=np.float64)
        init_players = [
            {"id": "p1", "name": "Foam", "team": "A", "click_px": [1.5, 10.0]},
            {"id": "p2", "name": "Kotty", "team": "A", "click_px": [4.5, 10.0]},
        ]
        frames_dets = []
        for f in range(20):
            tid_offset = 100 if f >= 10 else 0
            frames_dets.append(
                [
                    {"raw_track_id": 1 + tid_offset, "foot_court_m": [1.5 + 0.02 * f, 10.0]},
                    {"raw_track_id": 2 + tid_offset, "foot_court_m": [4.5 - 0.02 * f, 10.0]},
                ]
            )
        assigned, switches = assign_and_stitch_tracks(frames_dets, init_players, H)
        self.assertEqual(switches, 0)
        self.assertEqual(len(assigned), 20)
        self.assertAlmostEqual(assigned[19]["p1"]["foot_court_m"][0], 1.5 + 0.02 * 19)
        self.assertAlmostEqual(assigned[19]["p2"]["foot_court_m"][0], 4.5 - 0.02 * 19)

    def test_closeup_cut_filter_and_unstuck_player_reassociation(self):
        from ai_core.players import filter_court_player_detections

        H = np.eye(3, dtype=np.float64)
        dims_m = {"width": 6.1, "length": 13.4, "net_y": 6.7}
        # Simulate broadcast camera close-up cut where a player bbox occupies 78% of frame height
        closeup_dets = [
            {"raw_track_id": 1, "bbox_px": [80.0, 50.0, 620.0, 610.0], "conf": 0.91},
            {"raw_track_id": 2, "bbox_px": [3.0, 10.0, 4.0, 10.5], "conf": 0.85},
        ]
        filtered = filter_court_player_detections(closeup_dets, H, dims_m, vh=720, vw=1280, mode="doubles")
        self.assertEqual(filtered, [], "Close-up cut frame must yield empty active court players")

        # Simulate p1 initially seeded far at sideline corner [0.5, 13.3] while true player is active at [3.5, 10.0]
        init_players = [
            {"id": "p1", "name": "Foam", "team": "A", "click_px": [0.5, 13.3]},
            {"id": "p2", "name": "Blue", "team": "A", "click_px": [1.8, 10.5]},
        ]
        frames_dets = []
        for _ in range(15):
            frames_dets.append(
                [
                    {"raw_track_id": 10, "foot_court_m": [1.8, 10.5], "foot_px": [180.0, 500.0]},
                    {"raw_track_id": 11, "foot_court_m": [3.8, 10.0], "foot_px": [520.0, 480.0]},
                ]
            )
        assigned, _ = assign_and_stitch_tracks(frames_dets, init_players, H)
        self.assertIn("p1", assigned[10], "Stuck/missing p1 must re-associate to unmatched Team A player")
        self.assertAlmostEqual(assigned[10]["p1"]["foot_court_m"][0], 3.8)

    def test_hungarian_hsv_jersey_separation_and_dual_wrists(self):
        import numpy as np
        from ai_core.players import _appearance_distance, extract_torso_signature, select_wrist_points

        img = np.zeros((200, 300, 3), dtype=np.uint8)
        img[20:140, 20:120] = (0, 0, 220)   # Bright red jersey (BGR)
        img[20:140, 160:260] = (220, 0, 0)  # Bright blue jersey (BGR)

        kps_red = [[0.0, 0.0, 0.0] for _ in range(17)]
        kps_red[5] = [40.0, 40.0, 0.9]
        kps_red[6] = [100.0, 40.0, 0.9]
        kps_red[9] = [30.0, 18.0, 0.92]
        kps_red[10] = [110.0, 55.0, 0.88]
        kps_red[11] = [45.0, 120.0, 0.9]
        kps_red[12] = [95.0, 120.0, 0.9]

        wrists = select_wrist_points([20.0, 10.0, 120.0, 180.0], keypoints=kps_red)
        self.assertEqual(len(wrists), 2)
        self.assertLess(wrists[0][1], wrists[1][1])

        sig_red = extract_torso_signature(img, [20.0, 10.0, 120.0, 180.0], keypoints=kps_red)
        sig_blue = extract_torso_signature(img, [160.0, 10.0, 260.0, 180.0])
        self.assertIsNotNone(sig_red)
        self.assertEqual(len(sig_red), 11)
        self.assertGreaterEqual(_appearance_distance(sig_red, sig_blue), 0.22)

        H = np.eye(3, dtype=np.float64)
        init_players = [
            {"id": "p1", "name": "A1", "team": "A", "click_px": [1.5, 10.0], "torso_sig": sig_red},
            {"id": "p2", "name": "A2", "team": "A", "click_px": [4.5, 10.0], "torso_sig": sig_blue},
        ]
        # Two teammates cross horizontally at center x=3.0 around frame 7
        frames_dets = []
        for f in range(16):
            x_red = 1.5 + 0.2 * f
            x_blue = 4.5 - 0.2 * f
            frames_dets.append(
                [
                    {"raw_track_id": 1, "foot_court_m": [x_red, 10.0], "torso_sig": sig_red},
                    {"raw_track_id": 2, "foot_court_m": [x_blue, 10.2], "torso_sig": sig_blue},
                ]
            )
        assigned, switches = assign_and_stitch_tracks(frames_dets, init_players, H)
        self.assertEqual(switches, 0)
        self.assertAlmostEqual(assigned[15]["p1"]["foot_court_m"][0], 4.5, places=2)
        self.assertAlmostEqual(assigned[15]["p2"]["foot_court_m"][0], 1.5, places=2)

    def test_end_switch_across_cut_keeps_identity(self):
        from ai_core.players import extract_player_appearance, extract_torso_signature

        H = np.eye(3, dtype=np.float64)
        # Render two visually distinct players (red jersey vs cyan jersey)
        fr_before = np.zeros((400, 400, 3), dtype=np.uint8)
        fr_before[250:295, 165:225] = (0, 0, 230)    # near player p1: red jersey (BGR)
        fr_before[295:345, 165:225] = (30, 30, 30)   # dark shorts
        fr_before[60:95, 175:215] = (230, 180, 0)    # far player p3: cyan/blue jersey
        fr_before[95:125, 175:215] = (220, 220, 220) # white shorts

        box_near = [150.0, 220.0, 240.0, 360.0]
        box_far = [165.0, 40.0, 225.0, 140.0]
        sig_p1 = extract_torso_signature(fr_before, box_near)
        sig_p3 = extract_torso_signature(fr_before, box_far)
        app_p1 = extract_player_appearance(fr_before, box_near)
        app_p3 = extract_player_appearance(fr_before, box_far)

        init_players = [
            {"id": "p1", "name": "A1", "team": "A", "init_court_m": [3.0, 10.2]},
            {"id": "p3", "name": "B1", "team": "B", "init_court_m": [3.0, 3.0]},
        ]
        frames_dets = []
        for _ in range(6):
            frames_dets.append([
                {
                    "raw_track_id": 1, "bbox_px": box_near, "foot_px": [195.0, 360.0],
                    "foot_court_m": [3.0, 10.2], "conf": 0.9, "torso_sig": sig_p1, "app_sig": app_p1,
                },
                {
                    "raw_track_id": 2, "bbox_px": box_far, "foot_px": [195.0, 140.0],
                    "foot_court_m": [3.0, 3.0], "conf": 0.9, "torso_sig": sig_p3, "app_sig": app_p3,
                },
            ])
        # Simulated closeup/scoreboard cut
        for _ in range(4):
            frames_dets.append([])
        # Players reappear on opposite court halves!
        for _ in range(6):
            frames_dets.append([
                {
                    "raw_track_id": 10, "bbox_px": box_far, "foot_px": [195.0, 140.0],
                    "foot_court_m": [3.1, 3.1], "conf": 0.9, "torso_sig": sig_p1, "app_sig": app_p1,
                },
                {
                    "raw_track_id": 11, "bbox_px": box_near, "foot_px": [195.0, 360.0],
                    "foot_court_m": [3.1, 10.1], "conf": 0.9, "torso_sig": sig_p3, "app_sig": app_p3,
                },
            ])

        assigned, _ = assign_and_stitch_tracks(frames_dets, init_players, H)
        self.assertLess(assigned[14]["p1"]["foot_court_m"][1], 6.7, "p1 ring should follow player to far court")
        self.assertGreaterEqual(assigned[14]["p3"]["foot_court_m"][1], 6.7, "p3 ring should follow player to near court")

    def test_continuous_cross_net_walk_and_identical_jersey_shorts_separation(self):
        from ai_core.players import extract_player_appearance, extract_torso_signature

        H = np.eye(3, dtype=np.float64)
        # Two teammates wearing identical white shirts, separated by red vs blue shorts
        fr = np.zeros((300, 300, 3), dtype=np.uint8)
        fr[40:100, 40:100] = (235, 235, 235)   # white shirt p1
        fr[100:145, 40:100] = (0, 0, 230)      # red shorts p1
        fr[145:190, 40:100] = (0, 0, 230)      # red shoes p1

        fr[40:100, 160:220] = (235, 235, 235)  # identical white shirt p2
        fr[100:145, 160:220] = (230, 80, 0)    # blue shorts p2
        fr[145:190, 160:220] = (230, 80, 0)    # blue shoes p2

        b1 = [30.0, 15.0, 110.0, 195.0]
        b2 = [150.0, 15.0, 230.0, 195.0]
        app1 = extract_player_appearance(fr, b1)
        app2 = extract_player_appearance(fr, b2)
        t1 = extract_torso_signature(fr, b1)
        t2 = extract_torso_signature(fr, b2)

        init_players = [
            {"id": "p1", "name": "A1", "team": "A", "init_court_m": [1.5, 8.2]},
            {"id": "p2", "name": "A2", "team": "A", "init_court_m": [4.5, 8.2]},
        ]
        frames_dets = []
        # Partners cross horizontally while p1 walks across net from Y=8.2 -> Y=4.2
        for f in range(21):
            t = f / 20.0
            x1 = 1.5 + 3.0 * t
            y1 = 8.2 - 4.0 * t
            x2 = 4.5 - 3.0 * t
            y2 = 8.2 + 1.5 * t
            frames_dets.append([
                {
                    "raw_track_id": 1, "foot_px": [x1 * 60.0, y1 * 40.0],
                    "foot_court_m": [x1, y1], "conf": 0.9, "torso_sig": t1, "app_sig": app1,
                },
                {
                    "raw_track_id": 2, "foot_px": [x2 * 60.0, y2 * 40.0],
                    "foot_court_m": [x2, y2], "conf": 0.9, "torso_sig": t2, "app_sig": app2,
                },
            ])
        assigned, _ = assign_and_stitch_tracks(frames_dets, init_players, H)
        self.assertAlmostEqual(assigned[20]["p1"]["foot_court_m"][1], 4.2, places=2)
        self.assertAlmostEqual(assigned[20]["p1"]["foot_court_m"][0], 4.5, places=2)
        self.assertAlmostEqual(assigned[20]["p2"]["foot_court_m"][0], 1.5, places=2)


if __name__ == "__main__":
    unittest.main()
