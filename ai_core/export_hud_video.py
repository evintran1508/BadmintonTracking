from __future__ import annotations
import pathlib
import subprocess
from typing import Any, Dict
import cv2
import numpy as np
from ai_core.video_norm import resolve_ffmpeg_binaries


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    s = (hex_color or "").strip().lstrip("#")
    if len(s) != 6:
        return (238, 211, 34)
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b, g, r)


def export_hud_mp4(
    video_path: pathlib.Path,
    match_doc: Dict[str, Any],
    out_mp4_path: pathlib.Path,
) -> Dict[str, Any]:
    """Render HUD overlay onto video frames and encode browser-safe H.264/AAC MP4 via FFmpeg."""
    ffmpeg_bin, _ffprobe_bin = resolve_ffmpeg_binaries()
    cap = cv2.VideoCapture(str(video_path))
    fps = float(match_doc["video"]["fps"])
    vw = int(match_doc["video"]["width"])
    vh = int(match_doc["video"]["height"])
    start_frame = int(match_doc["video"].get("start_frame") or 0)
    out_w = vw - (vw % 2)
    out_h = vh - (vh % 2)

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_mp4_path.with_name(f"{out_mp4_path.name}.tmp.mp4")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
    ]
    if start_frame > 0:
        cmd.extend(["-ss", f"{start_frame / max(1.0, fps):.4f}"])
    cmd.extend(
        [
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(tmp_out),
        ]
    )
    err_log = out_mp4_path.with_name(f"{out_mp4_path.name}.ffmpeg.log")
    err_fh = err_log.open("wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fh)

    H = np.array(match_doc["court"]["homography_img_to_court"], dtype=np.float64).reshape(3, 3)
    H_inv = np.linalg.inv(H) if abs(np.linalg.det(H)) > 1e-9 else None

    def c2p(xm: float, ym: float) -> tuple[int, int] | None:
        if H_inv is None:
            return None
        v = H_inv @ np.array([xm, ym, 1.0], dtype=np.float64)
        if abs(v[2]) < 1e-6:
            return None
        return int(round(v[0] / v[2])), int(round(v[1] / v[2]))

    frames = match_doc["frames"]
    shots = match_doc["shots"]
    rendered = 0

    try:
        for idx, f_data in enumerate(frames):
            ok, img = cap.read()
            if not ok:
                break
            if img.shape[1] != out_w or img.shape[0] != out_h:
                img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)

            cv2.rectangle(img, (8, 8), (out_w - 8, 48), (22, 13, 9), -1)
            past_shots = [s for s in shots if s["frame"] <= idx]
            last_spd = past_shots[-1]["speed_kmh"] if past_shots else None
            spd_txt = f"{round(last_spd)} km/h" if last_spd is not None else "--"
            top_txt = f"TIME {f_data['t']:05.2f}s | SHOTS {len(past_shots)} | SPD {spd_txt}"
            cv2.putText(img, top_txt, (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (248, 189, 56), 2)

            for p in match_doc["players"]:
                pid = p["id"]
                pf = f_data["players"].get(pid)
                if not pf or not pf.get("foot_court_m"):
                    continue
                pt = c2p(*pf["foot_court_m"])
                col = _hex_to_bgr(p.get("color", ""))
                if pt is not None:
                    cv2.ellipse(img, pt, (22, 9), 0, 0, 360, col, 2)
                if pf.get("bbox_px"):
                    bx1, by1, _bx2, _by2 = [int(v) for v in pf["bbox_px"]]
                    cv2.putText(
                        img,
                        f"{p['name']} {pf['dist_cum_m']:.1f}m",
                        (max(8, bx1 - 10), max(60, by1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (255, 255, 255),
                        1,
                    )

            sf = f_data.get("shuttle", {})
            if sf.get("visible") and sf.get("x_px") is not None and sf.get("y_px") is not None:
                sx, sy = int(round(sf["x_px"])), int(round(sf["y_px"]))
                cv2.rectangle(img, (sx - 10, sy - 10), (sx + 10, sy + 10), (21, 204, 250), 2)

            assert proc.stdin is not None
            proc.stdin.write(img.tobytes())
            rendered += 1
    finally:
        cap.release()
        if proc.stdin is not None:
            proc.stdin.close()
        ret = proc.wait()
        err_fh.close()

    stderr_bytes = err_log.read_bytes() if err_log.exists() else b""
    err_log.unlink(missing_ok=True)
    if ret != 0 or not tmp_out.exists():
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg export failed ({ret}): {stderr_bytes.decode('utf-8', 'ignore')[-400:]}")
    tmp_out.replace(out_mp4_path)

    return {
        "out_mp4": str(out_mp4_path),
        "rendered_frames": rendered,
        "expected_frames": len(frames),
        "frame_lag": abs(rendered - len(frames)),
    }
