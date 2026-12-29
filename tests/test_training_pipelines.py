from __future__ import annotations
import pathlib
import tempfile
import unittest
import numpy as np

from ai_core.player_motion import (
    default_motion_model_path,
    load_player_motion_model,
    predict_next_court_pos,
)
from ai_core.shuttle import TRACKNET_H, TRACKNET_W, build_tracknetv3_model, load_tracknet_model
from scripts.train_tracknetv3 import generate_gaussian_heatmap, tracknetv3_focal_wbce_loss


class TestTrainingPipelines(unittest.TestCase):
    def test_player_motion_corrupt_raises_and_missing_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = pathlib.Path(tmp) / "missing.pt"
            self.assertIsNone(load_player_motion_model(missing))
            bad = pathlib.Path(tmp) / "player_motion_net_v1.pt"
            bad.write_bytes(b"not_a_valid_torch_ckpt")
            with self.assertRaises(ValueError):
                load_player_motion_model(bad)

    def test_player_motion_symmetry_zero_dt_and_recovery(self):
        mpath = default_motion_model_path()
        if not mpath.exists():
            self.skipTest("weights/player_motion_net_v1.pt not present on CI runner")
        bundle = load_player_motion_model(mpath)
        self.assertIsNotNone(bundle)

        # Near/far canonical symmetry check
        p_near, sig_n = predict_next_court_pos(bundle, (1.0, 12.2), (0.5, -0.4), dt_sec=0.8)
        p_far, sig_f = predict_next_court_pos(bundle, (5.1, 1.2), (-0.5, 0.4), dt_sec=0.8)
        self.assertAlmostEqual(p_near[0] + p_far[0], 6.1, places=3)
        self.assertAlmostEqual(p_near[1] + p_far[1], 13.4, places=3)
        self.assertAlmostEqual(sig_n, sig_f, places=3)

        # Near-zero dt keeps displacement tiny
        p_zero, _ = predict_next_court_pos(bundle, (1.2, 11.8), (0.0, 0.0), dt_sec=0.001)
        self.assertLess(float(np.hypot(p_zero[0] - 1.2, p_zero[1] - 11.8)), 0.15)

        # From deep corner (0.6, 12.8) with dt=1.0s, trained BWF model predicts recovery inward toward base (3.05, 10.0)
        p_rec, _ = predict_next_court_pos(bundle, (0.6, 12.8), (0.0, 0.0), dt_sec=1.0)
        d_before = float(np.hypot(0.6 - 3.05, 12.8 - 10.0))
        d_after = float(np.hypot(p_rec[0] - 3.05, p_rec[1] - 10.0))
        self.assertLess(d_after, d_before)

    def test_tracknetv3_synthetic_smoke_step_decreases_loss_and_reloads_strict(self):
        # Strictly unit-test smoke verification in tempfile.TemporaryDirectory() (Rule 8: never touches weights/)
        import torch

        torch.manual_seed(0)
        hm = generate_gaussian_heatmap(256.0, 144.0, width=TRACKNET_W, height=TRACKNET_H, sigma=2.5)
        self.assertAlmostEqual(float(hm[144, 256]), 1.0, places=4)
        self.assertEqual(hm.shape, (TRACKNET_H, TRACKNET_W))

        # Downscaled spatial tensor (64x64) keeps CPU unit test < 1s while testing exact TrackNetV3 graph + strict reload
        model = build_tracknetv3_model(in_dim=27, out_dim=8)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        xb = torch.rand((1, 27, 64, 64), dtype=torch.float32)
        yb = torch.from_numpy(
            np.stack([generate_gaussian_heatmap(32.0, 32.0, width=64, height=64, sigma=2.0) for _ in range(8)], axis=0)
        ).unsqueeze(0)

        with torch.no_grad():
            loss_before = float(tracknetv3_focal_wbce_loss(model(xb), yb).item())
        for _ in range(2):
            opt.zero_grad()
            loss = tracknetv3_focal_wbce_loss(model(xb), yb)
            loss.backward()
            opt.step()
        with torch.no_grad():
            loss_after = float(tracknetv3_focal_wbce_loss(model(xb), yb).item())
        self.assertLess(loss_after, loss_before)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)
            torch.save({"model": model.state_dict()}, str(tdir / "tracknetv3.pt"))
            loaded, _dev = load_tracknet_model(tdir)
            self.assertIsNotNone(loaded)


if __name__ == "__main__":
    unittest.main()
