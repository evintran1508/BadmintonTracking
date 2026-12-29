import json
import pathlib
import unittest
import numpy as np
from ai_core.players import (
    detect_match_mode_from_frames,
    detect_players_yolo_batch,
    select_foot_point,
    track_players_in_video,
)
from tests.synthetic_helpers import detect_synthetic_players


class TestPlayersTracker(unittest.TestCase):
    def test_detect_players_yolo_batch_parses_multi_frame_results(self):
        class _Arr:
            def __init__(self, data):
                self._data = data

            def tolist(self):
                return self._data

        class _Boxes:
            def __init__(self, xyxy, conf, cls):
                self.xyxy = _Arr(xyxy)
                self.conf = _Arr(conf)
                self.cls = _Arr(cls)

            def __len__(self):
                return len(self.xyxy._data)

        class _Keypoints:
            def __init__(self, data):
                self.data = _Arr(data)

        class _Res:
            def __init__(self, boxes, kps):
                self.boxes = boxes
                self.keypoints = kps

        class _FakeYolo:
            def __init__(self):
                self.batch_sizes = []

            def predict(self, imgs, **_kw):
                self.batch_sizes.append(len(imgs))
                kp_dummy = [[100.0, 200.0, 0.9]] * 17
                return [
                    _Res(_Boxes([[20.0, 40.0, 80.0, 180.0]], [0.91], [0]), _Keypoints([kp_dummy])),
                    _Res(_Boxes([], [], []), None),
                    _Res(
                        _Boxes([[30.0, 50.0, 90.0, 190.0], [10.0, 10.0, 20.0, 20.0]], [0.88, 0.77], [0, 32]),
                        _Keypoints([kp_dummy, kp_dummy]),
                    ),
                ]

        fake = _FakeYolo()
        frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(3)]
        out = detect_players_yolo_batch(frames, fake, imgsz=320)
        self.assertEqual(fake.batch_sizes, [3])
        self.assertEqual(len(out), 3)
        self.assertEqual(len(out[0]), 1)
        self.assertEqual(len(out[1]), 0)
        self.assertEqual(len(out[2]), 1)  # filters out non-person class 32
        self.assertAlmostEqual(out[0][0]["conf"], 0.91)
        self.assertIsNotNone(out[0][0]["torso_sig"])

    def test_select_foot_point_ankle_and_bbox_fallback(self):
        bbox = [100.0, 200.0, 160.0, 340.0]
        kps_good = [[0.0, 0.0, 0.0]] * 15 + [[122.0, 334.0, 0.9], [138.0, 336.0, 0.8]]
        fx, fy, used_ankle = select_foot_point(bbox, kps_good)
        self.assertTrue(used_ankle)
        self.assertAlmostEqual(fx, 130.0)
        self.assertAlmostEqual(fy, 335.0)

        kps_occ = [[0.0, 0.0, 0.0]] * 15 + [[122.0, 334.0, 0.2], [138.0, 336.0, 0.1]]
        fx2, fy2, used_ankle2 = select_foot_point(bbox, kps_occ)
        self.assertFalse(used_ankle2)
        self.assertAlmostEqual(fx2, 130.0)
        self.assertAlmostEqual(fy2, 340.0)

    def test_unit_players_on_synthetic_doubles_clips(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        out_dir = root / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        for clip_id in ("synthetic_dev_02", "synthetic_dev_03"):
            video_path = root / "fixtures" / "clips" / f"{clip_id}.mp4"
            calib = json.loads((root / "fixtures" / "labels" / f"{clip_id}.json").read_text(encoding="utf-8"))
            debug_mp4 = out_dir / f"debug_players_{clip_id}.mp4"
            out_json = out_dir / f"players_{clip_id}.json"

            data = track_players_in_video(
                video_path,
                calib,
                debug_video_path=debug_mp4,
                detector_fn=detect_synthetic_players,
            )
            out_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            self.assertTrue(debug_mp4.exists())
            self.assertGreater(debug_mp4.stat().st_size, 1000)
            self.assertGreaterEqual(data["coverage_4_players_ratio"], 0.95)
            for f in data["frames"]:
                self.assertLessEqual(len(f["detections"]), 4)

    def test_detect_match_mode_from_frames_singles_and_doubles(self):
        H_court_to_px = np.array([[100.0, 0.0, 340.0], [0.0, 40.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_outer = np.linalg.inv(H_court_to_px)
        dims = {"width": 6.1, "length": 13.4}

        def _det(xm, ym, bw=60.0, bh=120.0, conf=0.9):
            fx = 100.0 * xm + 340.0
            fy = 40.0 * ym + 120.0
            return {"bbox_px": [fx - bw / 2.0, fy - bh, fx + bw / 2.0, fy], "conf": conf}

        singles_frames = [
            [_det(2.5, 3.2), _det(2.8, 10.2), _det(-0.5, 6.0, bw=40.0, bh=90.0)],
            [_det(3.0, 2.8), _det(2.4, 10.6)],
            [_det(3.0, 7.0, bw=700.0, bh=560.0)],  # closeup cut should be ignored
        ]
        res_singles = detect_match_mode_from_frames(singles_frames, H_outer, dims, vh=720, vw=1280)
        self.assertEqual(res_singles["mode"], "singles")
        self.assertGreater(res_singles["singles_votes"], res_singles["doubles_votes"])
        self.assertEqual(res_singles["frames_evaluated"], 2)

        doubles_frames = [
            [_det(1.5, 3.0), _det(4.5, 3.0), _det(1.6, 10.5), _det(4.6, 10.5)],
            [_det(1.7, 3.2), _det(4.4, 3.1), _det(2.0, 10.0), _det(2.1, 10.1)],  # duplicate overlap < 0.65m
        ]
        res_doubles = detect_match_mode_from_frames(doubles_frames, H_outer, dims, vh=720, vw=1280)
        self.assertEqual(res_doubles["mode"], "doubles")
        self.assertGreater(res_doubles["doubles_votes"], res_doubles["singles_votes"])
        self.assertEqual(res_doubles["frames_evaluated"], 2)

    def test_seated_spectator_rejected_and_missing_player_recovered_from_neighbors(self):
        from ai_core.players import is_inside_court_polygon, recover_missing_players_from_neighbors

        dims = {"width": 6.1, "length": 13.4}
        # Seated spectator outside left sideline: shoulders y=300, hips y=360 (torso=60), ankles y=375 (leg_dy=15 < 0.65*60)
        kps_seated = [[0.0, 0.0, 0.0] for _ in range(17)]
        kps_seated[5] = [100.0, 300.0, 0.9]
        kps_seated[6] = [120.0, 300.0, 0.9]
        kps_seated[11] = [100.0, 360.0, 0.9]
        kps_seated[12] = [120.0, 360.0, 0.9]
        kps_seated[15] = [102.0, 375.0, 0.9]
        kps_seated[16] = [118.0, 375.0, 0.9]
        self.assertFalse(
            is_inside_court_polygon((-0.4, 7.0), dims, bbox_px=[90, 290, 140, 380], vh=480, vw=854, keypoints=kps_seated)
        )
        # Adjacent court player 1.4m outside sideline should be rejected in both halves
        self.assertFalse(is_inside_court_polygon((-1.4, 9.0), dims, bbox_px=[40, 260, 110, 420], vh=480, vw=854))

        seed_3 = [
            {"foot_court_m": [1.8, 10.2], "foot_px": [250.0, 420.0], "bbox_px": [220, 280, 280, 420], "conf": 0.9},
            {"foot_court_m": [4.4, 10.5], "foot_px": [560.0, 425.0], "bbox_px": [530, 280, 590, 425], "conf": 0.9},
            {"foot_court_m": [1.9, 3.2], "foot_px": [300.0, 270.0], "bbox_px": [280, 190, 320, 270], "conf": 0.9},
        ]
        neighbor = [
            seed_3
            + [{"foot_court_m": [4.5, 3.4], "foot_px": [480.0, 275.0], "bbox_px": [460, 195, 500, 275], "conf": 0.88}]
        ]
        merged = recover_missing_players_from_neighbors(seed_3, neighbor, mode="doubles", dims_m=dims)
        self.assertEqual(len(merged), 4)


if __name__ == "__main__":
    unittest.main()
