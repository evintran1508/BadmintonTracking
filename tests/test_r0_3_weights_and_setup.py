import pathlib
import subprocess
import sys
import tempfile
import unittest


class TestR0Task3WeightsAndSetup(unittest.TestCase):
    def setUp(self) -> None:
        self.root = pathlib.Path(__file__).resolve().parent.parent

    def test_weights_sha256_verifier_rejects_corrupt_and_passes_real_weights(self):
        from scripts.download_weights import WEIGHT_SPECS, verify_all_weights, verify_sha256

        self.assertIn("yolo11n-pose.pt", WEIGHT_SPECS)
        self.assertIn("tracknetv3.pt", WEIGHT_SPECS)

        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"corrupted_weights_bytes")
            corrupt_path = pathlib.Path(tf.name)
        try:
            with self.assertRaises(ValueError):
                verify_sha256(corrupt_path, "0" * 64)
        finally:
            corrupt_path.unlink(missing_ok=True)

        verified = verify_all_weights(self.root / "weights")
        self.assertTrue(verified["yolo11n-pose.pt"])
        self.assertTrue(verified["tracknetv3.pt"])

    def test_yolo11n_pose_loads_via_exact_plan_command(self):
        res = subprocess.run(
            [sys.executable, "-c", "from ultralytics import YOLO; YOLO('weights/yolo11n-pose.pt')"],
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)

    def test_ffmpeg_and_ffprobe_resolved_with_h264_support(self):
        from ai_core.video_norm import resolve_ffmpeg_binaries

        ffmpeg_bin, ffprobe_bin = resolve_ffmpeg_binaries()
        r1 = subprocess.run([ffmpeg_bin, "-encoders"], capture_output=True, text=True)
        self.assertEqual(r1.returncode, 0)
        self.assertIn("libx264", r1.stdout)

        r2 = subprocess.run([ffprobe_bin, "-version"], capture_output=True, text=True)
        self.assertEqual(r2.returncode, 0)

    def test_tracknetv3_loads_strict_checkpoint(self):
        from ai_core.shuttle import load_tracknet_model

        model, device = load_tracknet_model(self.root / "weights")
        self.assertIsNotNone(model)
        self.assertIn(device, ("cpu", "cuda"))

    def test_native_h264_still_enforces_upload_duration(self):
        from ai_core.video_norm import DEFAULT_MAX_DURATION_SEC, ensure_browser_compatible_video

        self.assertEqual(DEFAULT_MAX_DURATION_SEC, 900.0)
        src = self.root / "fixtures" / "reference" / "reference_match.mp4"
        with tempfile.TemporaryDirectory() as directory:
            dest = pathlib.Path(directory) / "browser.mp4"
            with self.assertRaisesRegex(PermissionError, "vượt giới hạn"):
                ensure_browser_compatible_video(src, dest, max_duration_sec=0.1)
            self.assertFalse(dest.exists())


    def test_ensure_browser_compatible_video_transcodes_non_h264(self):
        import cv2
        from ai_core.video_norm import ensure_browser_compatible_video

        out_dir = self.root / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Non-H264 video (mpeg4) should be transcoded to standard H264
        src_mpeg4 = self.root / "fixtures" / "clips" / "synthetic_dev_01.mp4"
        dst_h264 = out_dir / "test_norm_from_mpeg4.mp4"
        info = ensure_browser_compatible_video(src_mpeg4, dst_h264, max_duration_sec=60.0)
        self.assertTrue(info["transcoded"])
        self.assertEqual(info["codec"], "h264")
        self.assertTrue(dst_h264.exists())
        cap = cv2.VideoCapture(str(dst_h264))
        ok, fr = cap.read()
        cap.release()
        self.assertTrue(ok)
        self.assertIsNotNone(fr)

        # 2. Native H264 video should be fast-copied without re-encoding
        src_h264 = self.root / "fixtures" / "reference" / "reference_match.mp4"
        dst_fast = out_dir / "test_norm_fast.mp4"
        info2 = ensure_browser_compatible_video(src_h264, dst_fast, max_duration_sec=60.0)
        self.assertFalse(info2["transcoded"])
        self.assertEqual(info2["codec"], "h264")


if __name__ == "__main__":
    unittest.main()

