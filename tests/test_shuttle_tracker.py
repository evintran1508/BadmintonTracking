import json
import math
import pathlib
import unittest
from ai_core.shuttle import clean_shuttle_trajectory, track_shuttle_in_video
from tests.synthetic_helpers import detect_synthetic_shuttle


class TestShuttleTracker(unittest.TestCase):
    def test_tracknet_sequence_batches_with_string_device(self):
        """Regression: load_tracknet_model returns device as a str ('cpu'/'cuda'), not torch.device."""
        import numpy as np
        import torch
        from unittest import mock
        from ai_core import shuttle
        from ai_core.players import _ensure_torch_numpy_bridge

        _ensure_torch_numpy_bridge()
        class FakeNet(torch.nn.Module):
            def forward(self, x):  # (B, 27, H, W) -> (B, 8, H, W) with one bright blob per frame
                b, _c, h, w = x.shape
                out = torch.zeros((b, 8, h, w))
                out[:, :, 100:104, 200:204] = 0.95
                return out

        n = 19  # not a multiple of 8 or of the batch span -> exercises padding + partial batch
        frames = [np.zeros((shuttle.TRACKNET_H, shuttle.TRACKNET_W, 3), dtype=np.uint8) for _ in range(n)]
        seen = []
        with mock.patch.object(shuttle, "load_tracknet_model", return_value=(FakeNet(), "cpu")):
            res = shuttle._run_tracknetv3_sequence(
                frames, 1280, 720, progress_cb=lambda d, t: seen.append((d, t))
            )
        self.assertEqual(len(res), n)
        self.assertEqual([r["i"] for r in res], list(range(n)))
        self.assertTrue(all(r["visible"] for r in res))
        self.assertEqual(seen[-1], (n, n))

    def test_track_shuttle_in_video_streaming_chunks_and_progress(self):
        import torch
        from unittest import mock
        from ai_core import shuttle
        from ai_core.players import _ensure_torch_numpy_bridge

        _ensure_torch_numpy_bridge()
        root = pathlib.Path(__file__).resolve().parent.parent
        clip = root / "fixtures" / "clips" / "synthetic_dev_02.mp4"

        class FakeStreamNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                b, _c, h, w = x.shape
                out = torch.zeros((b, 8, h, w))
                out[:, :, 90:94, 180:184] = 0.92
                return out

        fake_net = FakeStreamNet()
        prog = []
        with mock.patch.object(shuttle, "require_tracknet_weights", return_value=clip), mock.patch.object(
            shuttle, "load_tracknet_model", return_value=(fake_net, "cpu")
        ):
            res = track_shuttle_in_video(
                clip,
                progress_cb=lambda d, t: prog.append((d, t)),
                excluded_frames={19, 20, 21},
            )
        self.assertEqual(res["total_frames"], 60)
        self.assertEqual(len(res["frames"]), 60)
        self.assertEqual([f["i"] for f in res["frames"]], list(range(60)))
        self.assertTrue(res["frames"][18]["visible"])
        self.assertTrue(res["frames"][22]["visible"])
        for frame in res["frames"][19:22]:
            self.assertFalse(frame["visible"])
            self.assertFalse(frame["court_visible"])
            self.assertIsNone(frame["x_px"])
        self.assertGreaterEqual(fake_net.calls, 2)
        self.assertGreaterEqual(len(prog), 2)
        self.assertEqual(prog[-1], (60, 60))

    def test_unit_shuttle_recall_and_debug_video_on_synthetic(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        out_dir = root / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        dbg_mp4 = out_dir / "debug_shuttle_synthetic_dev_02.mp4"
        lbl = json.loads((root / "fixtures" / "labels" / "synthetic_dev_02.json").read_text(encoding="utf-8"))

        data = track_shuttle_in_video(
            root / "fixtures" / "clips" / "synthetic_dev_02.mp4",
            lbl,
            debug_video_path=dbg_mp4,
            detector_fn=detect_synthetic_shuttle,
        )
        self.assertTrue(dbg_mp4.exists())
        self.assertGreaterEqual(data["recall_15px"], 0.70)

    def test_clean_shuttle_trajectory_outlier_and_gap_interpolation(self):
        raw = []
        for i in range(40):
            x = 200.0 + 4.0 * i
            y = 150.0 + 2.0 * i
            raw.append({"i": i, "x_px": x, "y_px": y, "visible": True, "conf": 0.85})

        raw[10]["x_px"] = 620.0
        raw[10]["y_px"] = 580.0
        for k in range(18, 23):
            raw[k] = {"i": k, "x_px": None, "y_px": None, "visible": False, "conf": 0.0}

        cleaned = clean_shuttle_trajectory(raw, fps=30.0, max_step_px=65.0, max_gap_sec=0.3)
        for k in range(18, 23):
            self.assertTrue(cleaned[k]["visible"], f"Short gap frame {k} should be interpolated")
        for i in range(1, len(cleaned)):
            if cleaned[i]["visible"] and cleaned[i - 1]["visible"]:
                step = math.hypot(
                    cleaned[i]["x_px"] - cleaned[i - 1]["x_px"],
                    cleaned[i]["y_px"] - cleaned[i - 1]["y_px"],
                )
                self.assertLessEqual(step, 65.0)

    def test_cross_gap_teleport_and_static_lock_suppressed(self):
        n = 160
        raw = [{"i": i, "x_px": None, "y_px": None, "visible": False, "conf": 0.0} for i in range(n)]
        # Coherent flying shuttle f=0..25
        for i in range(26):
            raw[i] = {"i": i, "x_px": 200.0 + i * 8.0, "y_px": 400.0 - i * 4.0, "visible": True, "conf": 0.85}
        # Two consecutive isolated teleport blips after short gap (regression check for NoneType crash)
        raw[28] = {"i": 28, "x_px": 920.0, "y_px": 60.0, "visible": True, "conf": 0.72}
        raw[31] = {"i": 31, "x_px": 120.0, "y_px": 85.0, "visible": True, "conf": 0.68}
        # Static dead shuttle / bright shoe sitting still for 22 frames (f=80..101)
        for i in range(80, 102):
            raw[i] = {"i": i, "x_px": 610.0 + (i % 2) * 0.5, "y_px": 515.0, "visible": True, "conf": 0.78}

        cleaned = clean_shuttle_trajectory(raw, fps=30.0, max_step_px=120.0, max_gap_sec=0.35)
        self.assertFalse(cleaned[28]["visible"], "Isolated cross-gap teleport blip must be suppressed")
        self.assertFalse(cleaned[31]["visible"], "Second consecutive isolated blip must be suppressed cleanly")
        self.assertFalse(any(cleaned[k]["visible"] for k in range(80, 102)), "Stationary lock must be suppressed")
        self.assertTrue(all(cleaned[k]["visible"] for k in range(0, 26)), "Real flying shuttle trajectory preserved")


if __name__ == "__main__":
    unittest.main()
