from __future__ import annotations
import datetime as dt
import json
import os
import pathlib
import subprocess
import sys
from typing import Any, Callable, Dict, Optional
from ai_core.pipeline import run_pipeline
from ai_core.video_norm import normalize_video_h264
from backend.db import DatabaseBackend
from backend.sessions import SessionStore
from backend.storage import create_storage_backend

MAX_DURATION_SEC = 900.0


class _JobCancelledError(RuntimeError):
    """Raised internally when a queued or running job is cancelled."""


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _make_redis(redis_url: str) -> Any:
    if not redis_url:
        return None
    try:
        import redis

        return redis.Redis.from_url(redis_url, socket_connect_timeout=3)
    except Exception:
        return None


def _is_cancelled(redis_conn: Any, db: DatabaseBackend, job_id: str) -> bool:
    if redis_conn is not None:
        try:
            if redis_conn.get(f"smashlog:job:{job_id}:cancelled"):
                return True
        except Exception:
            pass
    with db.connect() as conn:
        row = conn.fetchone("SELECT status FROM jobs WHERE job_id = ?", (job_id,))
        return bool(row and row.get("status") == "CANCELLED")


def _update_job_state(
    db: DatabaseBackend,
    redis_conn: Any,
    job_id: str,
    **fields: Any,
) -> None:
    fields["updated_at"] = _utc_now_iso()
    sets = ", ".join(f"{k} = ?" for k in fields)
    vals = list(fields.values()) + [job_id]
    with db.connect() as conn:
        conn.execute(f"UPDATE jobs SET {sets} WHERE job_id = ?", vals)
        conn.commit()
    if redis_conn is not None:
        try:
            mapping = {
                "status": str(fields.get("status", "")),
                "progress_pct": str(fields.get("progress_pct", "")),
                "message": str(fields.get("message", "")),
                "error_message": str(fields.get("error_message", "")),
            }
            clean = {k: v for k, v in mapping.items() if v != ""}
            if clean:
                redis_conn.hset(f"smashlog:job:{job_id}", mapping=clean)
                redis_conn.expire(f"smashlog:job:{job_id}", 86400)
        except Exception:
            pass


def process_video_job(
    job_id: str,
    storage_dir: str,
    database_url: str = "",
    redis_url: str = "",
    object_storage_url: str = "",
    pipeline_fn: Callable[..., Dict[str, Any]] = run_pipeline,
    normalize_fn: Callable[[pathlib.Path, pathlib.Path], float] = lambda i, o: normalize_video_h264(
        i, o, max_duration_sec=MAX_DURATION_SEC
    ),
) -> Dict[str, Any]:
    """RQ-compatible top-level video analysis worker task."""
    base_dir = pathlib.Path(storage_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    db = DatabaseBackend(sqlite_path=base_dir / "jobs.sqlite", database_url=database_url)
    storage = create_storage_backend(base_dir, object_storage_url=object_storage_url)
    session_store = SessionStore(base_dir, db=db, storage=storage)
    redis_conn = _make_redis(redis_url)

    with db.connect() as conn:
        job = conn.fetchone("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
    if not job:
        return {"ok": False, "error": f"Job not found: {job_id}"}
    if _is_cancelled(redis_conn, db, job_id):
        _update_job_state(db, redis_conn, job_id, status="CANCELLED", message="Đã hủy phân tích.")
        return {"ok": True, "status": "CANCELLED"}

    try:
        _update_job_state(
            db,
            redis_conn,
            job_id,
            status="PROCESSING",
            progress_pct=5,
            message="Đang chuẩn hóa video...",
            error_message="",
        )
        in_vid = storage.resolve_local_path(str(job["video_path"]))
        if in_vid is None or not in_vid.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp video đầu vào: {job['video_path']}")

        work_dir = base_dir / job_id
        work_dir.mkdir(parents=True, exist_ok=True)
        browser_vid = work_dir / "browser.mp4"
        normalize_fn(in_vid, browser_vid)

        if _is_cancelled(redis_conn, db, job_id):
            raise _JobCancelledError("Job cancelled after normalization")

        calib_data = json.loads(str(job.get("calib_json") or "{}"))
        max_frames = int(calib_data.get("max_frames") or 900)
        if "max_frames" in calib_data and int(calib_data["max_frames"]) == 0:
            max_frames = 0
        start_frame = int(calib_data.get("start_frame") or 0)

        def on_prog(pct: int) -> None:
            if _is_cancelled(redis_conn, db, job_id):
                raise _JobCancelledError("Job cancelled during pipeline")
            _update_job_state(db, redis_conn, job_id, progress_pct=pct)

        doc = pipeline_fn(
            in_vid,
            calib_data,
            match_id=job_id,
            max_frames=max_frames,
            start_frame=start_frame,
            progress_cb=on_prog,
        )
        if _is_cancelled(redis_conn, db, job_id):
            raise _JobCancelledError("Job cancelled before saving")

        match_out = work_dir / "match.json"
        if doc["video"]["total_frames"] > 500:
            match_text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
        else:
            match_text = json.dumps(doc, indent=2, ensure_ascii=False)
        match_out.write_text(match_text + "\n", encoding="utf-8")

        raw_match_ref = str(job.get("match_json_path") or match_out)
        if storage.backend_name == "s3":
            raw_match_ref = storage.put_file(f"jobs/{job_id}/match.json", match_out, "application/json")

        saved_session = session_store.save_session(
            doc,
            title=str(job.get("title") or "").strip() or None,
            session_id=job_id,
            video_path=in_vid,
            browser_video_path=browser_vid,
            match_json_path=match_out,
        )
        _update_job_state(
            db,
            redis_conn,
            job_id,
            status="COMPLETED",
            progress_pct=100,
            message="Hoàn tất phân tích.",
            match_json_path=raw_match_ref,
            session_id=saved_session["session_id"],
        )
        return {"ok": True, "status": "COMPLETED", "session_id": saved_session["session_id"]}
    except _JobCancelledError:
        _update_job_state(db, redis_conn, job_id, status="CANCELLED", message="Đã hủy phân tích.")
        return {"ok": True, "status": "CANCELLED"}
    except Exception as exc:
        _update_job_state(
            db,
            redis_conn,
            job_id,
            status="FAILED",
            message="Phân tích thất bại.",
            error_message=f"Lỗi xử lý video: {exc}",
        )
        # Fail fast on corrupt media / missing weights instead of wasting RQ retries
        if isinstance(exc, (ValueError, FileNotFoundError, PermissionError)):
            return {"ok": False, "status": "FAILED", "error": str(exc)}
        raise


def _export_status_path(base_dir: pathlib.Path, session_id: str) -> pathlib.Path:
    p = base_dir / session_id / "hud_export_status.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_export_status(base_dir: pathlib.Path, session_id: str, payload: Dict[str, Any]) -> None:
    _export_status_path(base_dir, session_id).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def export_hud_video_job(
    session_id: str,
    layers: Dict[str, bool],
    storage_dir: str,
    database_url: str = "",
    redis_url: str = "",
    object_storage_url: str = "",
) -> Dict[str, Any]:
    """Render MP4 video with baked-in Game AR HUD via frontend/scripts/export_hud_video.mjs."""
    root = pathlib.Path(__file__).resolve().parent.parent
    base_dir = pathlib.Path(storage_dir)
    db = DatabaseBackend(sqlite_path=base_dir / "jobs.sqlite", database_url=database_url)
    storage = create_storage_backend(base_dir, object_storage_url=object_storage_url)
    session_store = SessionStore(base_dir, db=db, storage=storage)

    status_payload: Dict[str, Any] = {
        "ok": True,
        "status": "EXPORTING",
        "progress": 5,
        "error": None,
    }
    write_export_status(base_dir, session_id, status_payload)
    try:
        row = session_store.get_raw_row(session_id)
        if not row:
            raise FileNotFoundError(f"Session not found: {session_id}")
        video_path = storage.resolve_local_path(str(row["browser_video_path"] or row["video_path"]))
        if not video_path or not video_path.exists():
            raise FileNotFoundError("Không tìm thấy video gốc để xuất HUD")

        match_doc = session_store.get_session_match(session_id)
        sess_dir = base_dir / session_id
        sess_dir.mkdir(parents=True, exist_ok=True)
        match_tmp = sess_dir / "hud_export_match.json"
        match_tmp.write_text(json.dumps(match_doc, ensure_ascii=False), encoding="utf-8")
        out_mp4 = sess_dir / "hud_export.mp4"

        script = root / "frontend" / "scripts" / "export_hud_video.mjs"
        proc = subprocess.run(
            [
                "node",
                str(script),
                "--video",
                str(video_path),
                "--match",
                str(match_tmp),
                "--out",
                str(out_mp4),
                "--layers",
                json.dumps(layers or {}),
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not out_mp4.exists():
            raise RuntimeError((proc.stderr or proc.stdout or "export_hud_video failed")[-400:])

        if storage.backend_name == "s3":
            storage.put_file(f"sessions/{session_id}/hud_export.mp4", out_mp4, "video/mp4")

        size_bytes = out_mp4.stat().st_size
        done_payload = {
            "ok": True,
            "status": "READY",
            "progress": 100,
            "video_url": f"/api/sessions/{session_id}/export/video.mp4",
            "size_bytes": size_bytes,
            "error": None,
        }
        write_export_status(base_dir, session_id, done_payload)
        return done_payload
    except Exception as exc:
        err_payload = {
            "ok": False,
            "status": "FAILED",
            "progress": 0,
            "error": str(exc),
        }
        write_export_status(base_dir, session_id, err_payload)
        return err_payload


def main() -> int:
    import redis
    from rq import SimpleWorker, Worker

    redis_url = os.environ.get("REDIS_URL", "redis://redis:6379/0").strip()
    queue_name = os.environ.get("RQ_QUEUE_NAME", "badminton-ai").strip()
    conn = redis.Redis.from_url(redis_url)
    worker_cls = SimpleWorker if sys.platform == "win32" else Worker
    print(f"Starting SmashLog RQ worker ({worker_cls.__name__}) on queue='{queue_name}'", flush=True)
    worker = worker_cls([queue_name], connection=conn)
    worker.work(with_scheduler=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
