from __future__ import annotations
import pathlib
import tempfile
import unittest
import numpy as np
from ai_core.shot_classifier import (
    FEATURE_NAMES,
    SHOT_CLASSES,
    default_model_path,
    default_seq_model_path,
    extract_shot_features,
    load_shot_classifier,
    predict_rally_shots_ml,
    predict_shot_type_ml,
)
from ai_core.shots import _classify_shot_type


class TestShotClassifierTier2(unittest.TestCase):
    def test_schema_has_all_seven_shot_classes(self):
        self.assertEqual(SHOT_CLASSES, ("Clear", "Drive", "Drop", "Lift", "Net", "Serve", "Smash"))
        self.assertEqual(len(FEATURE_NAMES), 26)

    def test_feature_vector_symmetry_and_length(self):
        f1 = extract_shot_features(
            (1.0, 12.0), (5.0, 2.0), flight_sec=0.5, is_overhead=True,
            hitter_m=(1.2, 12.2), opp_m=(3.1, 3.0),
        )
        f2 = extract_shot_features(
            (5.1, 1.4), (1.1, 11.4), flight_sec=0.5, is_overhead=True,
            hitter_m=(4.9, 1.2), opp_m=(3.0, 10.4),
        )
        self.assertEqual(f1.shape, (len(FEATURE_NAMES),))
        np.testing.assert_allclose(f1, f2, atol=1e-4)

    def test_high_speed_overhead_attack_not_swallowed_by_clear(self):
        lbl = _classify_shot_type(
            False,
            121.4,
            (1.5, 12.2),
            (3.0, 2.4),
            early_dy_norm=-2.0,
            v_after_30=18.0,
            peak_rise_px=26.0,
            flight_sec=0.48,
            is_overhead=True,
            frame_h=576.0,
        )
        self.assertEqual(lbl, "Smash")

    def test_corrupt_model_files_raise_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_job = pathlib.Path(tmp) / "shot_classifier_v1.joblib"
            bad_job.write_bytes(b"corrupt_not_joblib")
            with self.assertRaises(ValueError):
                load_shot_classifier(bad_job)
        with tempfile.TemporaryDirectory() as tmp:
            bad_pt = pathlib.Path(tmp) / "shot_seq_net_v1.pt"
            bad_pt.write_bytes(b"corrupt_not_torch")
            with self.assertRaises(ValueError):
                load_shot_classifier(bad_pt)

    def test_missing_model_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = pathlib.Path(tmp) / "absent.joblib"
            self.assertIsNone(load_shot_classifier(missing))

    def test_trained_shuttleset_ensemble_predicts_core_strokes_and_masks_mid_rally_serve(self):
        mpath = default_model_path()
        spath = default_seq_model_path()
        if not mpath.exists() and not spath.exists():
            self.skipTest("weights/shot_classifier_v1.joblib and shot_seq_net_v1.pt not present on CI runner")
        bundle = load_shot_classifier(mpath)
        self.assertIsNotNone(bundle)
        self.assertEqual(tuple(bundle["classes"]), SHOT_CLASSES)

        # Classic rally sequence: Serve -> Lift -> Smash -> Net
        seq = np.vstack([
            extract_shot_features(
                (3.0, 8.8), (3.1, 4.7), flight_sec=0.65, is_overhead=False,
                is_first_in_rally=True, shot_index_in_rally=0, hitter_m=(3.0, 8.8), opp_m=(3.0, 3.3),
            ),
            extract_shot_features(
                (3.1, 4.7), (1.5, 12.2), flight_sec=1.08, is_overhead=False,
                prev_from_m=(3.0, 8.8), prev_to_m=(3.1, 4.7), prev_flight_sec=0.65, prev_is_overhead=False,
                is_first_in_rally=False, shot_index_in_rally=1, hitter_m=(3.0, 4.4), opp_m=(2.8, 10.2),
            ),
            extract_shot_features(
                (1.5, 12.5), (4.2, 2.6), flight_sec=0.45, is_overhead=True,
                prev_from_m=(3.1, 4.7), prev_to_m=(1.5, 12.2), prev_flight_sec=1.08, prev_is_overhead=False,
                is_first_in_rally=False, shot_index_in_rally=2, hitter_m=(1.7, 12.2), opp_m=(3.0, 3.2),
            ),
            extract_shot_features(
                (4.2, 2.6), (2.5, 7.6), flight_sec=0.42, is_overhead=False,
                prev_from_m=(1.5, 12.5), prev_to_m=(4.2, 2.6), prev_flight_sec=0.45, prev_is_overhead=True,
                is_first_in_rally=False, shot_index_in_rally=3, hitter_m=(3.9, 2.8), opp_m=(2.2, 11.2),
            ),
        ])
        preds = predict_rally_shots_ml(bundle, seq, allow_serve_mask=[True, False, False, False])
        self.assertEqual(len(preds), 4)
        self.assertEqual(preds[0][0], "Serve")
        self.assertEqual(preds[2][0], "Smash")
        self.assertEqual(preds[3][0], "Net")
        for lbl, _prob in preds[1:]:
            self.assertNotEqual(lbl, "Serve")

        # Single-shot check: allow_serve=False never returns Serve even for serve-like kinematics
        lbl_srv_masked, _ = predict_shot_type_ml(bundle, seq[0], allow_serve=False)
        self.assertNotEqual(lbl_srv_masked, "Serve")

        # Classic Clear check (with realistic player/opponent positions)
        clear_feat = extract_shot_features(
            (2.0, 12.6), (3.8, 0.8), flight_sec=1.18, is_overhead=True,
            hitter_m=(2.1, 12.3), opp_m=(3.0, 3.3),
        )
        lbl_cl, conf_cl = predict_shot_type_ml(bundle, clear_feat, allow_serve=False)
        self.assertEqual(lbl_cl, "Clear")
        self.assertGreaterEqual(conf_cl, 0.45)


if __name__ == "__main__":
    unittest.main()
