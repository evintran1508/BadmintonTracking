from __future__ import annotations
import json
import os
import pathlib
import shutil
import subprocess
from typing import Any, Dict, Tuple

DEFAULT_MAX_DURATION_SEC = 900.0


def resolve_ffmpeg_binaries() -> Tuple[str, str]:
    """Resolve `ffmpeg` and `ffprobe` from system PATH or project-local `tools/ffmpeg/`."""
    root = pathlib.Path(__file__).resolve().parent.parent
    exe_suffix = ".exe" if os.name == "nt" else ""

    sys_ffmpeg = shutil.which("ffmpeg")
    sys_ffprobe = shutil.which("ffprobe")
    if sys_ffmpeg and sys_ffprobe:
        return sys_ffmpeg, sys_ffprobe

    tools_ffmpeg = root / "tools" / "ffmpeg"
    if tools_ffmpeg.exists():
        found_ffmpeg = next(tools_ffmpeg.rglob(f"ffmpeg{exe_suffix}"), None)
        found_ffprobe = next(tools_ffmpeg.rglob(f"ffprobe{exe_suffix}"), None)
        if found_ffmpeg and found_ffprobe:
            return str(found_ffmpeg), str(found_ffprobe)

    raise FileNotFoundError("Thiếu ffmpeg/ffprobe, hãy chạy make setup để cài đặt và kiểm tra ffmpeg.")


def probe_video_stream(in_path: pathlib.Path) -> Dict[str, Any]:
    """Probe duration, dimensions, and codec via `ffprobe`."""
    _ffmpeg_bin, ffprobe_bin = resolve_ffmpeg_binaries()
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name,r_frame_rate:format=duration",
            "-of",
            "json",
            str(in_path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise ValueError("Video tải lên bị hỏng hoặc định dạng không đọc được (MEDIA_ERR)")
    info = json.loads(proc.stdout or "{}")
    streams = info.get("streams") or []
    if not streams:
        raise ValueError("Video tải lên không có luồng hình ảnh hợp lệ")
    st = streams[0]
    width = int(st.get("width") or 0)
    height = int(st.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError("Video tải lên không có khung hình hợp lệ")
    dur = float((info.get("format") or {}).get("duration") or 0.0)
    return {"width": width, "height": height, "duration_sec": dur, "codec_name": st.get("codec_name", "")}


def normalize_video_h264(
    in_path: pathlib.Path,
    out_mp4_path: pathlib.Path,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
) -> float:
    """Normalize uploaded video to H.264 + AAC MP4 (`+faststart`) via `ffmpeg`, preserving audio & rotation."""
    meta = probe_video_stream(in_path)
    duration_sec = meta["duration_sec"]
    if duration_sec > max_duration_sec:
        raise PermissionError(f"Video dài {duration_sec:.1f}s vượt giới hạn {max_duration_sec}s")

    ffmpeg_bin, _ffprobe_bin = resolve_ffmpeg_binaries()
    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    is_same_file = False
    try:
        is_same_file = in_path.resolve() == out_mp4_path.resolve()
    except Exception:
        pass
    target_out = out_mp4_path if not is_same_file else out_mp4_path.with_name(f"{out_mp4_path.stem}_transcode_tmp.mp4")

    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(in_path),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-threads",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
            str(target_out),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not target_out.exists():
        raise ValueError(f"Lỗi chuyển mã H.264 bằng ffmpeg: {(proc.stderr or '')[-240:]}")

    if is_same_file:
        if out_mp4_path.exists():
            out_mp4_path.unlink()
        shutil.move(str(target_out), str(out_mp4_path))

    return duration_sec


def ensure_browser_compatible_video(
    in_path: pathlib.Path,
    out_mp4_path: pathlib.Path,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
) -> Dict[str, Any]:
    """Ensure video is encoded in standard H.264 + AAC (YUV420p) with faststart.
    Transcodes non-H.264 codecs (AV1, HEVC, VP9, etc.) or streams that OpenCV fails to read directly."""
    meta = probe_video_stream(in_path)
    duration_sec = meta["duration_sec"]
    if duration_sec > max_duration_sec:
        raise PermissionError(f"Video dài {duration_sec:.1f}s vượt giới hạn {max_duration_sec}s")
    codec = str(meta.get("codec_name", "")).lower()

    # Test if OpenCV can directly decode frames without error
    can_decode = False
    if codec in ("h264", "avc1"):
        import cv2
        cap = cv2.VideoCapture(str(in_path))
        if cap.isOpened():
            ok, fr = cap.read()
            vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if ok and fr is not None and vw > 0 and vh > 0:
                can_decode = True
        cap.release()

    if can_decode:
        try:
            if in_path.resolve() != out_mp4_path.resolve():
                out_mp4_path.parent.mkdir(parents=True, exist_ok=True)
                if in_path.name.startswith("uploaded_raw"):
                    os.replace(str(in_path), str(out_mp4_path))
                else:
                    shutil.copyfile(in_path, out_mp4_path)
        except Exception:
            shutil.copyfile(in_path, out_mp4_path)
        return {
            "transcoded": False,
            "codec": codec,
            "meta": meta,
        }

    # Transcode to standard H.264 + AAC (FFmpeg software decoding handles AV1, HEVC, VP9 cleanly)
    normalize_video_h264(in_path, out_mp4_path, max_duration_sec=max_duration_sec)
    out_meta = probe_video_stream(out_mp4_path)
    return {
        "transcoded": True,
        "codec": "h264",
        "original_codec": codec,
        "meta": out_meta,
    }

