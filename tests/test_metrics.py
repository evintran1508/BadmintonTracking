import json
import pathlib
import unittest
from ai_core.metrics import compute_player_metrics
from ai_core.players import track_players_in_video
from tests.synthetic_helpers import detect_synthetic_players


class TestPlayerMetrics(unittest.TestCase):
    def test_id_discontinuity_is_not_counted_as_a_sprint(self):
        _, summary = compute_player_metrics({"p1": [(1, 2)] * 20 + [(4, 12)] * 20}, fps=30)
        self.assertEqual(summary["p1"]["total_distance_m"], 0)
        self.assertEqual(summary["p1"]["max_speed_mps"], 0)

    def test_consistent_fast_motion_is_not_capped(self):
        _, summary = compute_player_metrics({"p1": [(1, i / 3) for i in range(30)]}, fps=30)
        self.assertAlmostEqual(summary["p1"]["max_speed_mps"], 10, places=1)

    def test_synthetic_walk_test_distance_within_10_percent(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        calib = json.loads((root / "fixtures" / "labels" / "synthetic_walk_test.json").read_text(encoding="utf-8"))
        tracked = track_players_in_video(
            root / "fixtures" / "synthetic_walk_test.mp4",
            calib,
            detector_fn=detect_synthetic_players,
        )
        raw_trajs = {
            "p1": [
                tuple(f["detections"][0]["foot_court_m"]) if f["detections"] else None
                for f in tracked["frames"]
            ]
        }
        frames_out, summary = compute_player_metrics(raw_trajs, fps=30.0)
        dist_m = summary["p1"]["total_distance_m"]
        rel_err = abs(dist_m - 13.4) / 13.4
        self.assertLessEqual(rel_err, 0.10, f"synthetic_walk_test distance {dist_m}m off by {rel_err*100:.1f}%")

        prev_d = 0.0
        prev_e = 100.0
        for f in frames_out:
            pf = f["p1"]
            self.assertLessEqual(pf["speed_mps"], 10.0)
            self.assertGreaterEqual(pf["dist_cum_m"], prev_d)
            self.assertLessEqual(pf["energy"], prev_e)
            prev_d = pf["dist_cum_m"]
            prev_e = pf["energy"]

    def test_savgol_smoothing_suppresses_jitter_and_caps_velocity(self):
        raw_pts = [(1.5, 10.0 + 0.05 * i) for i in range(30)]
        raw_pts[15] = (4.8, 12.5)
        frames_out, summary = compute_player_metrics({"p1": raw_pts}, fps=30.0)
        for f in frames_out:
            self.assertLessEqual(f["p1"]["speed_mps"], 10.0)
        z = summary["p1"]["zones_pct"]
        self.assertAlmostEqual(z["front"] + z["mid"] + z["back"], 100.0, delta=0.2)

    def test_long_gap_does_not_fabricate_distance_and_outlier_does_not_pin_speed(self):
        # 60 frames @ 30fps with a 30-frame (>0.6s) occlusion between far positions
        gap_pts = [(2.0, 10.0)] * 15 + [None] * 30 + [(5.5, 12.0)] * 15
        _, gap_sum = compute_player_metrics({"p1": gap_pts}, fps=30.0)
        self.assertLess(gap_sum["p1"]["total_distance_m"], 0.8)
        self.assertLess(gap_sum["p1"]["max_speed_mps"], 1.0)

        # Slow steady jog (~1.2 m/s) with an isolated 1-frame teleport spike
        jog_pts = [(1.5, 8.0 + 0.04 * i) for i in range(45)]
        jog_pts[22] = (5.2, 12.8)
        _, jog_sum = compute_player_metrics({"p1": jog_pts}, fps=30.0)
        self.assertLess(jog_sum["p1"]["max_speed_mps"], 3.0)


if __name__ == "__main__":
    unittest.main()
