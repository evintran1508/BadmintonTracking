import json
import pathlib
import unittest
from unittest.mock import patch

from ai_core.pipeline import run_pipeline
from backend.analytics import compute_session_analytics
from schema.models import MatchDocument
from tests.synthetic_helpers import detect_synthetic_players, detect_synthetic_shuttle


class TestUncalibratedAndAutoScalePipeline(unittest.TestCase):
    def test_empty_calib_points_triggers_silent_auto_scale_when_lines_clear(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        vid = root / "fixtures" / "clips" / "synthetic_dev_02.mp4"
        doc = run_pipeline(
            vid,
            {"mode": "doubles"},
            player_detector_fn=detect_synthetic_players,
            shuttle_detector_fn=detect_synthetic_shuttle,
        )
        MatchDocument.model_validate(doc)
        self.assertTrue(doc["court"]["calibrated"])
        self.assertIsNotNone(doc["court"]["homography_img_to_court"])
        self.assertTrue(any((s["total_distance_m"] or 0) > 0 for s in doc["summary"].values()))

    def test_uncalibrated_fallback_tracks_players_pose_shuttle_and_shots_honestly(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        vid = root / "fixtures" / "clips" / "synthetic_dev_02.mp4"

        def _det_with_pose(frame):
            dets = detect_synthetic_players(frame)
            out = []
            for d in dets:
                x1, y1, x2, y2 = d["bbox_px"]
                cx = (x1 + x2) * 0.5
                bh = y2 - y1
                kps = [[cx, y1 + bh * 0.5, 0.9] for _ in range(17)]
                kps[0] = [cx, y1 + bh * 0.12, 0.95]
                kps[5] = [x1 + 5, y1 + bh * 0.28, 0.95]
                kps[6] = [x2 - 5, y1 + bh * 0.28, 0.95]
                kps[9] = [x1, y1 + bh * 0.40, 0.95]
                kps[10] = [x2, y1 + bh * 0.22, 0.95]
                kps[11] = [x1 + 6, y1 + bh * 0.58, 0.95]
                kps[12] = [x2 - 6, y1 + bh * 0.58, 0.95]
                kps[13] = [x1 + 5, y1 + bh * 0.78, 0.95]
                kps[14] = [x2 - 5, y1 + bh * 0.78, 0.95]
                kps[15] = [x1 + 4, y2, 0.95]
                kps[16] = [x2 - 4, y2, 0.95]
                out.append({**d, "keypoints": kps})
            return out

        fake_auto = {
            "calib_points": [],
            "fallback_manual": True,
            "detection_score": 0.0,
            "best_frame_idx": 0,
        }
        with patch("ai_core.pipeline.auto_detect_court_points", return_value=fake_auto):
            doc = run_pipeline(
                vid,
                {"mode": "doubles"},
                player_detector_fn=_det_with_pose,
                shuttle_detector_fn=detect_synthetic_shuttle,
            )

        MatchDocument.model_validate(doc)
        self.assertFalse(doc["court"]["calibrated"])
        self.assertIsNone(doc["court"]["homography_img_to_court"])
        self.assertIsNone(doc["court"]["reproj_error_m"])
        self.assertEqual(doc["court"]["calib_points"], [])
        self.assertGreater(len(doc["players"]), 0)

        sample_frame = doc["frames"][5]
        self.assertTrue(any(pf["foot_px"] is not None for pf in sample_frame["players"].values()))
        self.assertTrue(any(pf["pose_px"] is not None and len(pf["pose_px"]) == 13 for pf in sample_frame["players"].values()))
        for pf in sample_frame["players"].values():
            self.assertIsNone(pf["foot_court_m"])
            self.assertIsNone(pf["speed_mps"])
            self.assertIsNone(pf["dist_cum_m"])

        for ps in doc["summary"].values():
            self.assertIsNone(ps["total_distance_m"])
            self.assertIsNone(ps["avg_speed_mps"])
            self.assertIsNone(ps["max_speed_mps"])
            self.assertIsNone(ps["zones_pct"])

        self.assertGreater(len(doc["shots"]), 0)
        for sh in doc["shots"]:
            self.assertIsNone(sh["speed_kmh"])
            self.assertIsNone(sh["from_court_m"])
            self.assertIsNone(sh["to_court_m"])
            self.assertIsNotNone(sh["contact_px"])

        analytics = compute_session_analytics(doc)
        self.assertFalse(analytics["calibrated"])
        self.assertIsNone(analytics["total_distance_m"])
        self.assertIsNone(analytics["max_player_speed_mps"])


if __name__ == "__main__":
    unittest.main()
