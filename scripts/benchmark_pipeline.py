from __future__ import annotations
import argparse
import json
import os
import pathlib
import platform
import sys
import tempfile
import time
from typing import Any, Dict, Optional

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from ai_core.pipeline import run_pipeline
from ai_core.video_norm import normalize_video_h264


def collect_hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "cpu_model": platform.processor() or platform.machine(),
        "cpu_cores": os.cpu_count() or 1,
        "python_version": platform.python_version(),
        "torch_version": None,
        "cuda_available": False,
        "gpu_name": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def format_markdown_table(result: Dict[str, Any]) -> str:
    t = result["timings"]
    hw = result["hardware"]
    total = float(t.get("total_end_to_end_sec") or t.get("total_pipeline_sec") or 0.001)
    rows = [
        ("Video H.264 Normalization (FFmpeg)", result.get("normalize_sec", 0.0)),
        ("Court Auto-Scale (Background)", t.get("court_auto_sec", 0.0)),
        ("Player Detection & Pose (YOLO11-Pose)", t.get("yolo_pose_sec", 0.0)),
        ("Track Stitch & Savitzky-Golay Smooth", t.get("stitch_smooth_sec", 0.0)),
        ("Shuttle Tracking (TrackNetV3)", t.get("tracknet_sec", 0.0)),
        ("Shots, Rallies, Metrics & Schema Check", t.get("shots_metrics_sec", 0.0)),
        ("JSON Serialization", t.get("json_serialize_sec", 0.0)),
    ]
    lines = [
        f"Hardware: {hw.get('gpu_name') or hw.get('cpu_model')} ({hw.get('cpu_cores')} cores), "
        f"device={t.get('device')}, Python {hw.get('python_version')}, PyTorch {hw.get('torch_version')}",
        f"Clip: {t.get('width')}x{t.get('height')} @ {t.get('fps')} fps, "
        f"{t.get('total_frames')} frames ({t.get('duration_sec')}s), stride={t.get('player_stride_effective')}, "
        f"calibrated={t.get('calibrated')}, mode={t.get('mode')}",
        "",
        "| Stage | Time (s) | Share |",
        "| --- | ---: | ---: |",
    ]
    for label, sec in rows:
        pct = (float(sec) / max(0.001, total)) * 100.0
        lines.append(f"| {label} | {float(sec):.3f} | {pct:.1f}% |")
    lines.append(f"| **Total Pipeline (excl. normalize)** | **{t.get('total_pipeline_sec', 0.0):.3f}** | - |")
    lines.append(f"| **Total End-to-End** | **{total:.3f}** | **100.0%** |")
    lines.append(f"| Realtime ratio (pipeline / duration) | {t.get('realtime_ratio')}x | - |")
    return "\n".join(lines)


def run_benchmark(
    video_path: pathlib.Path,
    max_frames: int = 240,
    start_frame: int = 0,
    player_stride: int = 0,
    mode: str = "auto",
    skip_normalize: bool = False,
    out_match: Optional[pathlib.Path] = None,
    out_json: Optional[pathlib.Path] = None,
    weights_dir: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    normalize_sec = 0.0
    pipeline_video = video_path
    with tempfile.TemporaryDirectory() as tmpdir:
        if not skip_normalize:
            t_norm = time.perf_counter()
            norm_path = pathlib.Path(tmpdir) / "normalized.mp4"
            normalize_video_h264(video_path, norm_path)
            normalize_sec = round(time.perf_counter() - t_norm, 3)
            pipeline_video = norm_path

        timings: Dict[str, Any] = {}
        calib_data: Dict[str, Any] = {"mode": mode, "calib_points": []}
        doc = run_pipeline(
            pipeline_video,
            calib_data,
            match_id=f"bench_{video_path.stem}",
            player_stride=player_stride,
            max_frames=max_frames,
            start_frame=start_frame,
            weights_dir=weights_dir,
            timings_out=timings,
        )

    t_json = time.perf_counter()
    if doc["video"]["total_frames"] > 500:
        out_text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
    else:
        out_text = json.dumps(doc, indent=2, ensure_ascii=False)
    json_bytes = len(out_text.encode("utf-8"))
    if out_match is not None:
        out_match.parent.mkdir(parents=True, exist_ok=True)
        out_match.write_text(out_text + "\n", encoding="utf-8")
    json_serialize_sec = round(time.perf_counter() - t_json, 3)

    timings["json_serialize_sec"] = json_serialize_sec
    timings["json_size_bytes"] = json_bytes
    timings["total_end_to_end_sec"] = round(
        normalize_sec + float(timings.get("total_pipeline_sec", 0.0)) + json_serialize_sec, 3
    )

    result: Dict[str, Any] = {
        "video": str(video_path),
        "normalize_sec": normalize_sec,
        "skipped_normalize": skip_normalize,
        "hardware": collect_hardware_info(),
        "timings": timings,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark SmashLog AI pipeline stages.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--max-frames", type=int, default=240)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--player-stride", type=int, default=0)
    parser.add_argument("--mode", default="auto", choices=("auto", "singles", "doubles"))
    parser.add_argument("--skip-normalize", action="store_true")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-match", default=None)
    parser.add_argument("--weights-dir", default=None)
    args = parser.parse_args()

    result = run_benchmark(
        pathlib.Path(args.video),
        max_frames=args.max_frames,
        start_frame=args.start_frame,
        player_stride=args.player_stride,
        mode=args.mode,
        skip_normalize=args.skip_normalize,
        out_match=pathlib.Path(args.out_match) if args.out_match else None,
        out_json=pathlib.Path(args.out_json) if args.out_json else None,
        weights_dir=pathlib.Path(args.weights_dir) if args.weights_dir else None,
    )
    print(format_markdown_table(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
