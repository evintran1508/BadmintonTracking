from __future__ import annotations
import pathlib
import tempfile
import unittest
import numpy as np

from ai_core.multi_view import (
    PlayAxisGeometry,
    estimate_play_axis,
    suppress_static_spectators,
    validate_auto_homography,
)
from ai_core.player_motion import (
    default_multiview_motion_model_path,
    load_multiview_player_motion_model,
    predict_next_px_pos,
)
from ai_core.players import _track_from_first_detection_px, auto_init_players_from_detections
from ai_core.shot_classifier import (
    MULTIVIEW_FEATURE_NAMES,
    SHOT_CLASSES,
    default_multiview_model_path,
    extract_multiview_shot_features,
    load_multiview_shot_classifier,
    predict_rally_shots_ml,
)


class TestMultiViewV2(unittest.TestCase):
    def test_estimate_play_axis_rear_oblique_side(self):
        # Rear view: near player y=510, far player y=260
        rear_frames = [
            [
                {"bbox_px": [480, 380, 540, 510], "foot_px": [510.0, 510.0 + i], "conf": 0.9},
                {"bbox_px": [490, 180, 535, 260], "foot_px": [512.0, 260.0 - i], "conf": 0.9},
            ]
            for i in range(6)
        ]
        pa_rear = estimate_play_axis(rear_frames, 1024, 576)
        self.assertEqual(pa_rear.view_type, "rear")
        self.assertGreater(pa_rear.u_y, 0.75)

        # Oblique corner: near-left (260, 460) vs far-right (760, 320)
        ob_frames = [
            [
                {"bbox_px": [220, 300, 300, 460], "foot_px": [260.0 + i * 2, 460.0], "conf": 0.9},
                {"bbox_px": [730, 220, 790, 320], "foot_px": [760.0 - i * 2, 320.0], "conf": 0.9},
            ]
            for i in range(6)
        ]
        pa_ob = estimate_play_axis(ob_frames, 1024, 576)
        self.assertEqual(pa_ob.view_type, "oblique")

        # Side view: left (200, 386) vs right (740, 390)
        side_frames = [
            [
                {"bbox_px": [175, 280, 225, 386], "foot_px": [200.0 + i * 3, 386.0], "conf": 0.9},
                {"bbox_px": [715, 280, 765, 390], "foot_px": [740.0 - i * 3, 390.0], "conf": 0.9},
            ]
            for i in range(6)
        ]
        pa_side = estimate_play_axis(side_frames, 1024, 576)
        self.assertEqual(pa_side.view_type, "side")
        self.assertGreater(pa_side.u_x, 0.88)

    def test_validate_auto_homography_rejects_side_view(self):
        side_frames = [
            [
                {"bbox_px": [175, 280, 225, 386], "foot_px": [200.0, 386.0], "conf": 0.9},
                {"bbox_px": [715, 280, 765, 390], "foot_px": [740.0, 390.0], "conf": 0.9},
            ]
            for _ in range(10)
        ]
        pa_side = estimate_play_axis(side_frames, 1024, 576)
        fake_H = np.eye(3, dtype=np.float64)
        self.assertFalse(
            validate_auto_homography(
                fake_H, {"width": 5.18, "length": 13.4}, side_frames, pa_side, 1024, 576, mode="singles"
            )
        )

    def test_suppress_static_spectators_removes_bench_keeps_players(self):
        frames = []
        for i in range(16):
            frames.append([
                # Static bench spectator on left border
                {"bbox_px": [20, 260, 58, 350], "foot_px": [39.0, 350.0], "conf": 0.55},
                # Active left player moving 90px horizontally
                {"bbox_px": [180 + i * 6, 260, 240 + i * 6, 390], "foot_px": [210.0 + i * 6, 390.0], "conf": 0.85},
                # Active right player moving 80px horizontally
                {"bbox_px": [740 - i * 5, 260, 800 - i * 5, 390], "foot_px": [770.0 - i * 5, 390.0], "conf": 0.85},
            ])
        cleaned = suppress_static_spectators(frames, 1024, 576)
        self.assertTrue(all(len(fd) == 2 for fd in cleaned))
        for fd in cleaned:
            xs = [d["foot_px"][0] for d in fd]
            self.assertTrue(all(x > 100.0 for x in xs))

    def test_side_view_px_tracker_zero_id_swaps_and_recovery(self):
        pa = PlayAxisGeometry(1.0, 0.0, 512.0, 388.0, "side", 260.0, 1.0)
        mv_path = default_multiview_motion_model_path()
        mv_model = load_multiview_player_motion_model(mv_path) if mv_path.exists() else None
        dets_seq = []
        for i in range(25):
            lx = 220.0 + 180.0 * np.sin(i * 0.22)
            rx = 780.0 - 160.0 * np.sin(i * 0.22)
            frame_d = []
            # Drop right player for 4 frames to test occlusion recovery
            if not (10 <= i <= 13):
                frame_d.append({
                    "bbox_px": [rx - 25, 280, rx + 25, 390],
                    "foot_px": [rx, 390.0],
                    "conf": 0.85,
                })
            frame_d.append({
                "bbox_px": [lx - 25, 276, lx + 25, 386],
                "foot_px": [lx, 386.0],
                "conf": 0.85,
            })
            dets_seq.append(frame_d)

        init_p = auto_init_players_from_detections(dets_seq[0], mode="singles", dims_m=None, fill_missing=False, play_axis=pa)
        self.assertEqual(len(init_p), 2)
        assigned, switches = _track_from_first_detection_px(
            dets_seq, init_p, stride_frames=1, exact_seed=True, play_axis=pa, mv_motion_model=mv_model
        )
        self.assertEqual(switches, 0)
        for i, fm in enumerate(assigned):
            self.assertIn("p3", fm)
            if not (10 <= i <= 13):
                self.assertIn("p1", fm)
                self.assertGreater(fm["p1"]["foot_px"][0], fm["p3"]["foot_px"][0])

    def test_multiview_motion_and_shot_classifiers_corrupt_and_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = pathlib.Path(tmp) / "shot_multiview_hgb_v2.joblib"
            bad.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                load_multiview_shot_classifier(bad)

        mv_p = default_multiview_model_path()
        if not mv_p.exists():
            self.skipTest("Multi-view v2 weights not yet present")
        bundle = load_multiview_shot_classifier(mv_p)
        self.assertIsNotNone(bundle)
        self.assertEqual(tuple(bundle["classes"]), SHOT_CLASSES)
        self.assertEqual(len(MULTIVIEW_FEATURE_NAMES), 28)

        pa_side = PlayAxisGeometry(1.0, 0.0, 512.0, 390.0, "side", 260.0, 1.0)
        # Side-view Clear: high parabolic arc (chord_rise 170px), slow 1.15s flight
        f_clear = extract_multiview_shot_features(
            (200, 260), (810, 260), 1.15, True, (200, 390), 115.0, (740, 390), 115.0, (810, 390),
            pa_side, launch_speed_px_30=22.0, end_speed_px_30=9.0, launch_dy_px_30=-14.0, chord_rise_px=170.0, apex_t_frac=0.52,
        )
        # Side-view Smash: flat steep fast downward shot (0.40s, minimal rise)
        f_smash = extract_multiview_shot_features(
            (210, 210), (740, 340), 0.40, True, (210, 390), 115.0, (720, 390), 115.0, (740, 390),
            pa_side, launch_speed_px_30=52.0, end_speed_px_30=28.0, launch_dy_px_30=9.0, chord_rise_px=8.0, apex_t_frac=0.25,
        )
        # Side-view Net: tight exchange close to net (x=470 -> x=560)
        f_net = extract_multiview_shot_features(
            (465, 315), (565, 320), 0.62, False, (445, 390), 115.0, (585, 390), 115.0, (575, 390),
            pa_side, launch_speed_px_30=9.0, end_speed_px_30=4.0, launch_dy_px_30=-5.0, chord_rise_px=38.0, apex_t_frac=0.5,
        )
        preds = predict_rally_shots_ml(bundle, np.vstack([f_clear, f_smash, f_net]), allow_serve_mask=[False, False, False])
        self.assertEqual(preds[0][0], "Clear")
        self.assertEqual(preds[1][0], "Smash")
        self.assertEqual(preds[2][0], "Net")

        # Side-view motion symmetry check
        mm_p = default_multiview_motion_model_path()
        if mm_p.exists():
            mm = load_multiview_player_motion_model(mm_p)
            p_r, _ = predict_next_px_pos(mm, (772.0, 390.0), (-20.0, 0.0), 0.8, 115.0, pa_side)
            p_l, _ = predict_next_px_pos(mm, (252.0, 390.0), (20.0, 0.0), 0.8, 115.0, pa_side)
            self.assertAlmostEqual(p_r[0] + p_l[0], 1024.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
