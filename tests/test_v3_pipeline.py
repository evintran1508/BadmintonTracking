from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from ai_core.multi_view import PlayAxisGeometry
from ai_core.players import detect_match_mode_from_frames
from ai_core.shot_classifier import (
    SHOT_CLASSES,
    V3_SHOT_FEATURE_NAMES,
    build_v3_shot_seq_net,
    extract_v3_shot_features,
    load_v3_shot_classifier,
    predict_rally_shots_ml,
)
from ai_core.shuttle import TRACKNET_H, TRACKNET_W, _extract_heatmap_peak


class TestV3Pipeline(unittest.TestCase):
    def test_v3_shot_features_shape_and_court_zero_mask(self):
        pa = PlayAxisGeometry(0.0, 1.0, 512.0, 288.0, "rear", 120.0, 0.72)
        f_with = extract_v3_shot_features(
            start_px=(400.0, 220.0),
            end_px=(600.0, 400.0),
            flight_sec=0.55,
            is_overhead=True,
            hitter_foot_px=(400.0, 320.0),
            hitter_bh=110.0,
            opp_foot_px=(590.0, 460.0),
            opp_bh=150.0,
            next_hitter_foot_px=(600.0, 455.0),
            play_axis=pa,
            launch_speed_px_30=14.0,
            end_speed_px_30=9.0,
            launch_dy_px_30=5.0,
            chord_rise_px=12.0,
            apex_t_frac=0.35,
            from_m=(2.0, 2.5),
            to_m=(4.5, 11.2),
            hitter_m=(2.0, 2.5),
            opp_m=(4.0, 10.5),
        )
        f_without = extract_v3_shot_features(
            start_px=(400.0, 220.0),
            end_px=(600.0, 400.0),
            flight_sec=0.55,
            is_overhead=True,
            hitter_foot_px=(400.0, 320.0),
            hitter_bh=110.0,
            opp_foot_px=(590.0, 460.0),
            opp_bh=150.0,
            next_hitter_foot_px=(600.0, 455.0),
            play_axis=pa,
            launch_speed_px_30=14.0,
            end_speed_px_30=9.0,
            launch_dy_px_30=5.0,
            chord_rise_px=12.0,
            apex_t_frac=0.35,
            from_m=None,
            to_m=None,
        )
        self.assertEqual(f_with.shape, (len(V3_SHOT_FEATURE_NAMES),))
        self.assertEqual(len(V3_SHOT_FEATURE_NAMES), 50)
        self.assertEqual(float(f_with[28]), 1.0)
        self.assertTrue(np.allclose(f_without[28:], 0.0))
        self.assertTrue(np.allclose(f_with[:28], f_without[:28]))

    def test_v3_seq_net_save_load_and_temperature_scaling(self):
        import torch

        net = build_v3_shot_seq_net(in_dim=50, hidden_dim=32, num_classes=len(SHOT_CLASSES), dropout=0.0)
        net.eval()
        x = np.random.default_rng(7).normal(size=(4, 50)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            pt_path = pathlib.Path(td) / "shot_v3_seq.pt"
            torch.save(
                {
                    "state_dict": net.state_dict(),
                    "arch": "v3_bigru_attn",
                    "model_name": "ShotSeqNetV3",
                    "classes": list(SHOT_CLASSES),
                    "feature_names": list(V3_SHOT_FEATURE_NAMES),
                    "in_dim": 50,
                    "hidden_dim": 32,
                    "temperature": 1.5,
                },
                str(pt_path),
            )
            bundle = load_v3_shot_classifier(pt_path)
            self.assertIsNotNone(bundle)
            self.assertEqual(bundle["seq_temperature"], 1.5)
            preds = predict_rally_shots_ml(bundle, x, allow_serve_mask=[True, False, False, False])
            self.assertEqual(len(preds), 4)
            for lbl, conf in preds[1:]:
                self.assertNotEqual(lbl, "Serve")
                self.assertGreaterEqual(conf, 0.0)
                self.assertLessEqual(conf, 1.0)

    def test_shuttle_hysteresis_recovers_near_prediction_and_rejects_far(self):
        hm = np.zeros((TRACKNET_H, TRACKNET_W), dtype=np.float32)
        # Faint 0.24 blob centered around (200, 140) in heatmap coords -> (400, 280) in 1024x576
        hm[139:142, 199:202] = 0.24
        near = _extract_heatmap_peak(hm, 1024, 576, threshold=0.35, pred_xy=(405.0, 282.0))
        far = _extract_heatmap_peak(hm, 1024, 576, threshold=0.35, pred_xy=(600.0, 400.0))
        no_pred = _extract_heatmap_peak(hm, 1024, 576, threshold=0.35, pred_xy=None)
        self.assertTrue(near["visible"])
        self.assertFalse(far["visible"])
        self.assertFalse(no_pred["visible"])

    def test_detect_match_mode_rejects_seated_spectators_in_singles(self):
        def _seated_kp(cx: float, top_y: float):
            kp = [[0.0, 0.0, 0.0] for _ in range(17)]
            kp[5] = [cx - 8, top_y + 20, 0.9]
            kp[6] = [cx + 8, top_y + 20, 0.9]
            kp[11] = [cx - 8, top_y + 52, 0.9]
            kp[12] = [cx + 8, top_y + 52, 0.9]
            kp[15] = [cx - 8, top_y + 62, 0.9]  # leg_dy=10 < 0.62*32 -> seated!
            kp[16] = [cx + 8, top_y + 62, 0.9]
            return kp

        def _standing_kp(cx: float, top_y: float, bh: float):
            kp = [[0.0, 0.0, 0.0] for _ in range(17)]
            kp[5] = [cx - 10, top_y + 0.2 * bh, 0.9]
            kp[6] = [cx + 10, top_y + 0.2 * bh, 0.9]
            kp[11] = [cx - 10, top_y + 0.5 * bh, 0.9]
            kp[12] = [cx + 10, top_y + 0.5 * bh, 0.9]
            kp[15] = [cx - 10, top_y + 0.95 * bh, 0.9]
            kp[16] = [cx + 10, top_y + 0.95 * bh, 0.9]
            return kp

        frames = [
            [
                {"raw_track_id": 1, "bbox_px": [380, 260, 440, 420], "conf": 0.9, "keypoints": _standing_kp(410, 260, 160)},
                {"raw_track_id": 2, "bbox_px": [690, 200, 740, 320], "conf": 0.9, "keypoints": _standing_kp(715, 200, 120)},
                {"raw_track_id": 3, "bbox_px": [60, 260, 110, 340], "conf": 0.85, "keypoints": _seated_kp(85, 260)},
                {"raw_track_id": 4, "bbox_px": [115, 265, 165, 345], "conf": 0.85, "keypoints": _seated_kp(140, 265)},
            ]
            for _ in range(6)
        ]
        res = detect_match_mode_from_frames(frames, None, None, 576, 1024)
        self.assertEqual(res["mode"], "singles")


if __name__ == "__main__":
    unittest.main()
