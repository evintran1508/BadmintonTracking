from __future__ import annotations
import datetime as dt
import json
import os
import pathlib
import re
import shutil
import threading
import uuid
from typing import Any, Dict, Optional
import cv2
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from ai_core.auto_setup import probe_video_auto_setup
from ai_core.pipeline import run_pipeline
from ai_core.video_norm import normalize_video_h264
from backend.db import DatabaseBackend
from backend.pdf_export import export_session_pdf
from backend.queue_rq import JobQueueClient
from backend.security import (
    AuthGuard,
    SlidingWindowRateLimiter,
    validate_uploaded_video_file,
)
from backend.sessions import SessionStore
from backend.storage import StorageBackend, create_storage_backend
from backend.worker import (
    export_hud_video_job,
    process_video_job,
    write_export_status,
)

MAX_UPLOAD_MB = 300.0
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
MAX_DURATION_SEC = 900.0
_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _sanitize_id(raw: str, prefix: str = "id") -> str:
    clean = _SAFE_ID_RE.sub("", str(raw or ""))[:64]
    return clean or f"{prefix}_{uuid.uuid4().hex[:8]}"


def _sanitize_ext(ext: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9.]", "", str(ext or ".mp4")).lower()
    if not clean.startswith("."):
        clean = f".{clean}"
    if clean not in (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"):
        return ".mp4"
    return clean


def normalize_video_for_browser(in_path: pathlib.Path, out_mp4_path: pathlib.Path) -> float:
    return normalize_video_h264(in_path, out_mp4_path, max_duration_sec=MAX_DURATION_SEC)


def create_app(
    storage_dir: Optional[pathlib.Path] = None,
    pipeline_fn: Any = run_pipeline,
    database_url: Optional[str] = None,
    redis_url: Optional[str] = None,
    object_storage_url: Optional[str] = None,
    auth_required: Optional[bool] = None,
    api_auth_token: Optional[str] = None,
    rate_limiter: Optional[SlidingWindowRateLimiter] = None,
    queue_client: Optional[JobQueueClient] = None,
    auto_setup_fn: Any = probe_video_auto_setup,
) -> FastAPI:
    root = pathlib.Path(__file__).resolve().parent.parent
    base_dir = pathlib.Path(storage_dir) if storage_dir else (root / "out" / "storage")
    base_dir.mkdir(parents=True, exist_ok=True)
    drafts_dir = base_dir / "_drafts"
    chunks_dir = base_dir / "_chunks"
    drafts_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    db_url = (database_url if database_url is not None else os.environ.get("DATABASE_URL", "")).strip()
    r_url = (redis_url if redis_url is not None else os.environ.get("REDIS_URL", "")).strip()
    s3_url = (
        object_storage_url
        if object_storage_url is not None
        else os.environ.get("OBJECT_STORAGE_URL", "")
    ).strip()

    db = DatabaseBackend(sqlite_path=base_dir / "jobs.sqlite", database_url=db_url)
    storage: StorageBackend = create_storage_backend(base_dir, object_storage_url=s3_url)
    session_store = SessionStore(base_dir, db=db, storage=storage)
    queue = queue_client or JobQueueClient(redis_url=r_url)
    limiter = rate_limiter or SlidingWindowRateLimiter(redis_client=queue.redis_client)
    auth = AuthGuard(auth_required=auth_required, api_token=api_auth_token)

    upload_status_lock = threading.Lock()
    upload_statuses: Dict[str, Dict[str, Any]] = {}
    last_draft_id: Dict[str, str] = {"id": ""}

    def _get_job(job_id: str) -> Dict[str, Any]:
        with db.connect() as conn:
            row = conn.fetchone("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
            if not row:
                raise HTTPException(status_code=404, detail="Job not found")
            return row

    def _update_job(job_id: str, **fields: Any) -> None:
        fields["updated_at"] = _utc_now_iso()
        sets = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [job_id]
        with db.connect() as conn:
            conn.execute(f"UPDATE jobs SET {sets} WHERE job_id = ?", vals)
            conn.commit()

    def _run_worker_in_process(job_id: str) -> None:
        process_video_job(
            job_id=job_id,
            storage_dir=str(base_dir),
            database_url=db_url,
            redis_url=r_url,
            object_storage_url=s3_url,
            pipeline_fn=pipeline_fn,
            normalize_fn=normalize_video_for_browser,
        )

    def _run_export_in_process(session_id: str, layers: Dict[str, bool]) -> None:
        export_hud_video_job(
            session_id=session_id,
            layers=layers,
            storage_dir=str(base_dir),
            database_url=db_url,
            redis_url=r_url,
            object_storage_url=s3_url,
        )

    def _resolve_draft_video(draft_id: Optional[str]) -> Optional[pathlib.Path]:
        candidates = []
        if draft_id:
            candidates.append(_sanitize_id(draft_id, "draft"))
        if last_draft_id["id"]:
            candidates.append(last_draft_id["id"])
        for did in candidates:
            dpath = drafts_dir / did / "input.mp4"
            if dpath.exists():
                return dpath
            if storage.backend_name == "s3":
                ref = f"s3://{getattr(storage, 'bucket', 'smashlog')}/drafts/{did}/input.mp4"
                resolved = storage.resolve_local_path(ref)
                if resolved and resolved.exists():
                    return resolved
        return None

    def _probe_and_prepare_draft(draft_id: str, raw_path: pathlib.Path, mode: str = "auto") -> Dict[str, Any]:
        meta = validate_uploaded_video_file(raw_path, max_mb=MAX_UPLOAD_MB, max_duration_sec=MAX_DURATION_SEC)
        draft_dir = drafts_dir / draft_id
        draft_dir.mkdir(parents=True, exist_ok=True)
        norm_path = draft_dir / "input.mp4"
        transcoded = False
        if meta.get("codec_name") == "h264" and raw_path.suffix.lower() == ".mp4":
            if raw_path.resolve() != norm_path.resolve():
                shutil.copy2(str(raw_path), str(norm_path))
        else:
            normalize_video_for_browser(raw_path, norm_path)
            transcoded = True

        if storage.backend_name == "s3":
            storage.put_file(f"drafts/{draft_id}/input.mp4", norm_path, "video/mp4")

        try:
            probe_res = auto_setup_fn(
                norm_path,
                mode=mode,
                codec=str(meta.get("codec_name") or "h264"),
                transcoded=transcoded,
            )
        except Exception as exc:
            # Allow upload metadata return if weights aren't loaded yet; pipeline will still fail explicitly.
            cap = cv2.VideoCapture(str(norm_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0) if cap.isOpened() else float(meta.get("fps") or 30.0)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else int(meta.get("frames") or 0)
            vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or meta["width"]) if cap.isOpened() else meta["width"]
            vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or meta["height"]) if cap.isOpened() else meta["height"]
            if cap.isOpened():
                cap.release()
            probe_res = {
                "ok": True,
                "mode": "doubles" if mode != "singles" else "singles",
                "auto_detected_mode": False,
                "width": vw,
                "height": vh,
                "fps": fps,
                "frames": frames,
                "durationSec": round(meta["duration_sec"] or (frames / max(1.0, fps)), 2),
                "transcoded": transcoded,
                "codec": meta.get("codec_name") or "h264",
                "calib_points": [],
                "fallback_manual": False,
                "best_frame_idx": 0,
                "anchor_frame_idx": None,
                "detection_score": 0.0,
                "initial_players": [],
                "probe_warning": str(exc),
            }

        last_draft_id["id"] = draft_id
        version = uuid.uuid4().hex[:8]
        probe_res["draft_id"] = draft_id
        probe_res["video_version"] = version
        probe_res["videoUrl"] = f"/uploaded_input.mp4?draft={draft_id}&v={version}"
        return probe_res

    app = FastAPI(title="SmashLog Badminton AI Backend", version="2.0.0")

    @app.get("/api/health")
    def health_check() -> JSONResponse:
        db_ok, db_info = db.ping()
        q_ok, q_info = queue.ping()
        s_ok, s_info = storage.ping()
        all_ok = db_ok and q_ok and s_ok
        return JSONResponse(
            status_code=200 if all_ok else 503,
            content={
                "ok": all_ok,
                "status": "healthy" if all_ok else "degraded",
                "db": {"ok": db_ok, "backend": db_info},
                "redis": {"ok": q_ok, "backend": q_info},
                "storage": {"ok": s_ok, "backend": s_info},
            },
        )

    @app.get("/api/system-status")
    def system_status() -> Dict[str, Any]:
        return {
            "ok": True,
            "ready": True,
            "mode": "local",
            "queue_depth": queue.queue_depth(),
            "db_backend": db.backend_name,
            "storage_backend": storage.backend_name,
            "queue_backend": queue.backend_name,
        }

    @app.get("/api/match")
    def get_active_match(
        session: Optional[str] = Query(default=None),
        load: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        if session:
            try:
                return session_store.get_session_match(session)
            except (KeyError, FileNotFoundError) as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        if load == "last":
            sessions = session_store.list_sessions()
            if sessions:
                try:
                    return session_store.get_session_match(sessions[0]["session_id"])
                except (KeyError, FileNotFoundError):
                    pass
        return {"empty": True}

    @app.delete("/api/match")
    def clear_active_match(request: Request) -> Dict[str, Any]:
        auth.verify(request)
        last_draft_id["id"] = ""
        return {"ok": True}

    @app.post("/api/upload-video")
    async def upload_video(request: Request, ext: str = Query(default=".mp4")) -> Dict[str, Any]:
        auth.verify(request)
        limiter.enforce(request, "upload")
        safe_ext = _sanitize_ext(ext)
        draft_id = f"draft_{uuid.uuid4().hex[:10]}"
        draft_dir = drafts_dir / draft_id
        draft_dir.mkdir(parents=True, exist_ok=True)
        raw_path = draft_dir / f"raw{safe_ext}"

        total_bytes = 0
        with raw_path.open("wb") as fh:
            async for chunk in request.stream():
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    fh.close()
                    raw_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Dung lượng video vượt quá giới hạn {int(MAX_UPLOAD_MB)} MB",
                    )
                fh.write(chunk)

        try:
            return _probe_and_prepare_draft(draft_id, raw_path, mode="auto")
        except HTTPException:
            shutil.rmtree(draft_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(draft_dir, ignore_errors=True)
            raise HTTPException(status_code=422, detail=f"Không đọc được video tải lên: {exc}") from exc

    @app.post("/api/upload-chunk")
    async def upload_chunk(
        request: Request,
        id: str = Query(...),
        index: int = Query(...),
        total: int = Query(...),
        ext: str = Query(default=".mp4"),
    ) -> Dict[str, Any]:
        auth.verify(request)
        limiter.enforce(request, "upload")
        if index < 0 or total < 1 or index >= total:
            raise HTTPException(status_code=400, detail="Chỉ số chunk không hợp lệ")
        up_id = _sanitize_id(id, "up")
        up_dir = chunks_dir / up_id
        up_dir.mkdir(parents=True, exist_ok=True)
        body = await request.body()

        existing_bytes = sum(p.stat().st_size for p in up_dir.glob("chunk_*"))
        if existing_bytes + len(body) > MAX_UPLOAD_BYTES:
            shutil.rmtree(up_dir, ignore_errors=True)
            raise HTTPException(
                status_code=413,
                detail=f"Tổng dung lượng video vượt quá giới hạn {int(MAX_UPLOAD_MB)} MB",
            )
        (up_dir / f"chunk_{index:05d}").write_bytes(body)
        return {"ok": True, "id": up_id, "index": index, "received_bytes": len(body)}

    @app.post("/api/upload-complete")
    def upload_complete(request: Request, payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        auth.verify(request)
        limiter.enforce(request, "upload")
        up_id = _sanitize_id(str(payload.get("id") or ""), "up")
        total = int(payload.get("total") or 0)
        safe_ext = _sanitize_ext(str(payload.get("ext") or ".mp4"))
        req_mode = str(payload.get("mode") or "auto")
        up_dir = chunks_dir / up_id
        if total < 1 or not up_dir.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy các phần video đã tải")

        draft_id = f"draft_{uuid.uuid4().hex[:10]}"
        draft_dir = drafts_dir / draft_id
        draft_dir.mkdir(parents=True, exist_ok=True)
        raw_path = draft_dir / f"raw{safe_ext}"

        total_bytes = 0
        with raw_path.open("wb") as out_fh:
            for i in range(total):
                cpath = up_dir / f"chunk_{i:05d}"
                if not cpath.exists():
                    shutil.rmtree(draft_dir, ignore_errors=True)
                    raise HTTPException(status_code=400, detail=f"Thiếu chunk #{i}")
                data = cpath.read_bytes()
                total_bytes += len(data)
                if total_bytes > MAX_UPLOAD_BYTES:
                    out_fh.close()
                    shutil.rmtree(draft_dir, ignore_errors=True)
                    shutil.rmtree(up_dir, ignore_errors=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Tổng dung lượng video vượt quá giới hạn {int(MAX_UPLOAD_MB)} MB",
                    )
                out_fh.write(data)
        shutil.rmtree(up_dir, ignore_errors=True)

        with upload_status_lock:
            upload_statuses[up_id] = {"ok": True, "status": "PROCESSING", "result": None, "error": None}

        def _finish_upload() -> None:
            try:
                res = _probe_and_prepare_draft(draft_id, raw_path, mode=req_mode)
                with upload_status_lock:
                    upload_statuses[up_id] = {"ok": True, "status": "COMPLETED", "result": res, "error": None}
            except HTTPException as http_exc:
                with upload_status_lock:
                    upload_statuses[up_id] = {
                        "ok": False,
                        "status": "FAILED",
                        "result": None,
                        "error": str(http_exc.detail),
                    }
            except Exception as exc:
                with upload_status_lock:
                    upload_statuses[up_id] = {"ok": False, "status": "FAILED", "result": None, "error": str(exc)}

        threading.Thread(target=_finish_upload, daemon=True).start()
        return {"ok": True, "id": up_id, "status": "PROCESSING"}

    @app.get("/api/upload-status")
    def upload_status(id: str = Query(...)) -> Dict[str, Any]:
        up_id = _sanitize_id(id, "up")
        with upload_status_lock:
            st = upload_statuses.get(up_id)
        if not st:
            raise HTTPException(status_code=404, detail="Không tìm thấy trạng thái tải lên")
        return st

    @app.get("/uploaded_input.mp4")
    def get_uploaded_input(draft: Optional[str] = Query(default=None)) -> FileResponse:
        vpath = _resolve_draft_video(draft)
        if not vpath or not vpath.exists():
            raise HTTPException(status_code=404, detail="Chưa có video tải lên")
        return FileResponse(str(vpath), media_type="video/mp4")

    @app.post("/api/auto-setup")
    def auto_setup(request: Request, payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        auth.verify(request)
        limiter.enforce(request, "default")
        vpath = _resolve_draft_video(payload.get("draft_id"))
        if not vpath or not vpath.exists():
            raise HTTPException(status_code=404, detail="Chưa có video tải lên để nhận diện VĐV")
        cur_frame = payload.get("currentFrame")
        max_frames = int(payload.get("max_frames") or 0)
        mode = str(payload.get("mode") or "auto")
        try:
            return auto_setup_fn(
                vpath,
                mode=mode,
                custom_frame=int(cur_frame) if cur_frame is not None else None,
                max_frames=max_frames,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/process")
    def start_process(request: Request, payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        auth.verify(request)
        limiter.enforce(request, "process")
        draft_id = str(payload.get("draft_id") or last_draft_id["id"] or "")
        vpath = _resolve_draft_video(draft_id)
        if not vpath or not vpath.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy video draft để phân tích")

        job_id = f"job_{uuid.uuid4().hex[:10]}"
        job_dir = base_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        in_vid = job_dir / "input.mp4"
        browser_vid = job_dir / "browser.mp4"
        match_out = job_dir / "match.json"
        shutil.copy2(str(vpath), str(in_vid))

        video_ref = str(in_vid)
        if storage.backend_name == "s3":
            video_ref = storage.put_file(f"jobs/{job_id}/input.mp4", in_vid, "video/mp4")

        calib_payload = {
            "mode": payload.get("mode") or "auto",
            "calib_points": payload.get("calib_points") or [],
            "initial_players": payload.get("initial_players") or [],
            "anchor_frame_idx": payload.get("anchor_frame_idx"),
            "max_frames": payload.get("max_frames", 0),
            "start_frame": payload.get("start_frame", 0),
        }
        title = str(payload.get("title") or "").strip()
        now = _utc_now_iso()
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, status, progress_pct, message, error_message,
                    video_path, browser_video_path, calib_json, match_json_path,
                    session_id, draft_id, title, rq_job_id, created_at, updated_at
                )
                VALUES (?, 'QUEUED', 0, 'Đang xếp hàng chờ phân tích...', '', ?, ?, ?, ?, '', ?, ?, '', ?, ?)
                """,
                (
                    job_id,
                    video_ref,
                    str(browser_vid),
                    json.dumps(calib_payload, ensure_ascii=False),
                    str(match_out),
                    draft_id,
                    title,
                    now,
                    now,
                ),
            )
            conn.commit()

        rq_id = queue.enqueue_video_job(
            job_id=job_id,
            storage_dir=str(base_dir),
            database_url=db_url,
            object_storage_url=s3_url,
            fallback_fn=_run_worker_in_process,
            run_sync=False,
        )
        _update_job(job_id, rq_job_id=rq_id)
        return {"ok": True, "job_id": job_id, "status": "QUEUED"}

    @app.get("/api/process-status")
    def get_process_status(job_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        if not job_id:
            with db.connect() as conn:
                row = conn.fetchone("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 1")
            if not row:
                return {"ok": True, "status": "IDLE", "progress": 0, "queue_position": 0}
        else:
            row = _get_job(job_id)

        jid = str(row["job_id"])
        status = str(row["status"])
        progress = int(row.get("progress_pct") or 0)
        message = str(row.get("message") or "")
        error_msg = str(row.get("error_message") or "") or None
        live = queue.get_live_progress(jid)
        if live:
            if live.get("progress_pct", "").isdigit():
                progress = max(progress, int(live["progress_pct"]))
            if live.get("message"):
                message = live["message"]

        resp: Dict[str, Any] = {
            "ok": True,
            "job_id": jid,
            "status": status,
            "progress": progress,
            "message": message,
            "queue_position": queue.queue_depth() if status == "QUEUED" else 0,
            "session_id": row.get("session_id") or None,
            "title": row.get("title") or None,
            "error": error_msg,
        }
        calib_raw = row.get("calib_json")
        if calib_raw:
            try:
                c_obj = json.loads(str(calib_raw))
                resp["mode"] = c_obj.get("mode") or None
                resp["initial_players"] = c_obj.get("initial_players") or []
                resp["anchor_frame_idx"] = c_obj.get("anchor_frame_idx")
            except Exception:
                pass
        if status == "COMPLETED":
            m_path = storage.resolve_local_path(str(row["match_json_path"]))
            if m_path and m_path.exists():
                resp["match"] = json.loads(m_path.read_text(encoding="utf-8"))
        return resp

    @app.post("/api/cancel-process")
    def cancel_process(request: Request, job_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        auth.verify(request)
        if not job_id:
            with db.connect() as conn:
                row = conn.fetchone(
                    "SELECT job_id FROM jobs WHERE status IN ('QUEUED','PENDING','PROCESSING') ORDER BY created_at DESC LIMIT 1"
                )
            if not row:
                return {"ok": True, "status": "IDLE"}
            job_id = str(row["job_id"])
        _get_job(job_id)
        queue.cancel_job(job_id)
        _update_job(job_id, status="CANCELLED", message="Đã hủy phân tích.")
        return {"ok": True, "job_id": job_id, "status": "CANCELLED"}

    @app.post("/api/jobs")
    async def create_job(
        request: Request,
        video: UploadFile = File(...),
        calib_json: str = Form(...),
        declared_size_mb: float = Form(0.0),
        run_sync: str = Form("0"),
    ) -> Dict[str, Any]:
        auth.verify(request)
        limiter.enforce(request, "process")
        raw_bytes = await video.read()
        size_mb = max(declared_size_mb, len(raw_bytes) / (1024 * 1024))
        if size_mb > MAX_UPLOAD_MB:
            raise HTTPException(status_code=413, detail=f"Dung lượng video ({size_mb:.1f} MB) vượt quá 300 MB")

        job_id = f"job_{uuid.uuid4().hex[:10]}"
        job_dir = base_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        in_vid = job_dir / "input.mp4"
        browser_vid = job_dir / "browser.mp4"
        match_out = job_dir / "match.json"
        in_vid.write_bytes(raw_bytes)

        cap = cv2.VideoCapture(str(in_vid))
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            if frames > 0 and (frames / max(1.0, fps)) > MAX_DURATION_SEC:
                raise HTTPException(
                    status_code=413,
                    detail=f"Độ dài video vượt quá giới hạn {int(MAX_DURATION_SEC // 60)} phút ({int(MAX_DURATION_SEC)}s)",
                )

        video_ref = str(in_vid)
        if storage.backend_name == "s3":
            video_ref = storage.put_file(f"jobs/{job_id}/input.mp4", in_vid, "video/mp4")

        now = _utc_now_iso()
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, status, progress_pct, message, error_message,
                    video_path, browser_video_path, calib_json, match_json_path,
                    session_id, draft_id, title, rq_job_id, created_at, updated_at
                )
                VALUES (?, 'PENDING', 0, '', '', ?, ?, ?, ?, '', '', '', '', ?, ?)
                """,
                (job_id, video_ref, str(browser_vid), calib_json, str(match_out), now, now),
            )
            conn.commit()

        rq_id = queue.enqueue_video_job(
            job_id=job_id,
            storage_dir=str(base_dir),
            database_url=db_url,
            object_storage_url=s3_url,
            fallback_fn=_run_worker_in_process,
            run_sync=(run_sync == "1"),
        )
        _update_job(job_id, rq_job_id=rq_id)
        return _get_job(job_id)

    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> Dict[str, Any]:
        return _get_job(job_id)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(request: Request, job_id: str) -> Dict[str, Any]:
        auth.verify(request)
        _get_job(job_id)
        queue.cancel_job(job_id)
        _update_job(job_id, status="CANCELLED")
        return _get_job(job_id)

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(request: Request, job_id: str, run_sync: str = "0") -> Dict[str, Any]:
        auth.verify(request)
        _get_job(job_id)
        _update_job(job_id, status="PENDING", progress_pct=0, error_message="")
        if run_sync == "1":
            _run_worker_in_process(job_id)
        return _get_job(job_id)

    @app.get("/api/jobs/{job_id}/match")
    def get_job_match(job_id: str) -> Dict[str, Any]:
        job = _get_job(job_id)
        if job["status"] != "COMPLETED":
            raise HTTPException(status_code=409, detail=f"Job status is {job['status']}")
        m_path = storage.resolve_local_path(str(job["match_json_path"]))
        if not m_path or not m_path.exists():
            raise HTTPException(status_code=404, detail="Match JSON not found")
        return json.loads(m_path.read_text(encoding="utf-8"))

    @app.get("/api/jobs/{job_id}/video")
    def get_job_video(job_id: str) -> FileResponse:
        job = _get_job(job_id)
        vpath = storage.resolve_local_path(str(job["browser_video_path"]))
        if not vpath or not vpath.exists():
            vpath = storage.resolve_local_path(str(job["video_path"]))
        if not vpath or not vpath.exists():
            raise HTTPException(status_code=404, detail="Video not found")
        media_type = "video/webm" if vpath.suffix.lower() == ".webm" else "video/mp4"
        return FileResponse(str(vpath), media_type=media_type)

    @app.delete("/api/jobs/{job_id}")
    def delete_job(request: Request, job_id: str) -> Dict[str, Any]:
        auth.verify(request)
        job = _get_job(job_id)
        for key in ("video_path", "browser_video_path", "match_json_path"):
            raw_ref = job.get(key)
            if raw_ref:
                storage.delete(str(raw_ref))
        if storage.backend_name == "s3":
            storage.delete_prefix(f"jobs/{job_id}/")
        with db.connect() as conn:
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            conn.commit()
        try:
            session_store.delete_session(job_id)
        except KeyError:
            pass
        return {"deleted": job_id}

    @app.get("/api/sessions")
    def list_sessions(
        mode: Optional[str] = Query(default=None),
        q: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        return {"sessions": session_store.list_sessions(mode=mode, query=q)}

    @app.post("/api/sessions")
    def save_session(request: Request, payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        auth.verify(request)
        match_doc = payload.get("match")
        if not isinstance(match_doc, dict):
            raise HTTPException(status_code=422, detail="Thiếu dữ liệu match hợp lệ")
        vpath = pathlib.Path(payload["video_path"]) if payload.get("video_path") else None
        bvpath = pathlib.Path(payload["browser_video_path"]) if payload.get("browser_video_path") else None
        return session_store.save_session(
            match_doc,
            title=payload.get("title"),
            notes=payload.get("notes") or "",
            played_at=payload.get("played_at"),
            session_id=payload.get("session_id"),
            video_path=vpath,
            browser_video_path=bvpath,
        )

    @app.get("/api/sessions/compare")
    def compare_sessions(ids: str = Query(...)) -> Dict[str, Any]:
        id_list = [x.strip() for x in ids.split(",") if x.strip()]
        if len(id_list) < 2:
            raise HTTPException(status_code=422, detail="Cần chọn ít nhất 2 buổi để so sánh")
        try:
            return session_store.compare_sessions(id_list)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> Dict[str, Any]:
        try:
            return session_store.get_session(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/match")
    def get_session_match(session_id: str) -> Dict[str, Any]:
        try:
            return session_store.get_session_match(session_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/video")
    def get_session_video(session_id: str) -> FileResponse:
        vpath = session_store.resolve_video_path(session_id)
        if not vpath or not vpath.exists():
            raise HTTPException(status_code=404, detail="Video not found for session")
        media_type = "video/webm" if vpath.suffix.lower() == ".webm" else "video/mp4"
        return FileResponse(str(vpath), media_type=media_type)

    @app.get("/api/sessions/{session_id}/thumb.jpg")
    def get_session_thumbnail(session_id: str) -> FileResponse:
        thumb_path = session_store.ensure_thumbnail(session_id)
        if not thumb_path or not thumb_path.exists():
            raise HTTPException(status_code=404, detail="Thumbnail not found for session")
        return FileResponse(str(thumb_path), media_type="image/jpeg")

    @app.patch("/api/sessions/{session_id}")
    def patch_session(request: Request, session_id: str, payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        auth.verify(request)
        try:
            return session_store.update_session_edits(session_id, payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/sessions/{session_id}")
    def delete_session(request: Request, session_id: str) -> Dict[str, Any]:
        auth.verify(request)
        try:
            res = session_store.delete_session(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        with db.connect() as conn:
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (session_id,))
            conn.commit()
        return res

    def _build_pdf_for_session(session_id: str, frontend_url: Optional[str] = None) -> pathlib.Path:
        row = session_store.get_raw_row(session_id)
        if not row:
            raise HTTPException(status_code=404, detail="Session not found")
        existing = session_store.resolve_pdf_path(session_id)
        if existing:
            return existing
        sess = session_store.get_session(session_id)
        match_doc = session_store.get_session_match(session_id)
        out_pdf = base_dir / session_id / "report.pdf"
        try:
            export_session_pdf(sess, match_doc, out_pdf, storage_dir=base_dir, frontend_url=frontend_url)
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        session_store.set_pdf_path(session_id, out_pdf)
        return out_pdf

    @app.post("/api/sessions/{session_id}/report/pdf")
    def generate_session_pdf(
        request: Request,
        session_id: str,
        payload: Optional[Dict[str, Any]] = Body(default=None),
    ) -> Dict[str, Any]:
        auth.verify(request)
        limiter.enforce(request, "export")
        f_url = (payload or {}).get("frontend_url")
        pdf_path = _build_pdf_for_session(session_id, frontend_url=f_url)
        return {
            "ok": True,
            "session_id": session_id,
            "pdf_url": f"/api/sessions/{session_id}/report.pdf",
            "size_bytes": pdf_path.stat().st_size,
        }

    @app.get("/api/sessions/{session_id}/report.pdf")
    def download_session_pdf(session_id: str) -> FileResponse:
        pdf_path = _build_pdf_for_session(session_id)
        return FileResponse(str(pdf_path), media_type="application/pdf", filename=f"{session_id}_report.pdf")

    @app.post("/api/sessions/{session_id}/export/video")
    def start_export_video(
        request: Request,
        session_id: str,
        payload: Optional[Dict[str, Any]] = Body(default=None),
    ) -> Dict[str, Any]:
        auth.verify(request)
        limiter.enforce(request, "export")
        row = session_store.get_raw_row(session_id)
        if not row:
            raise HTTPException(status_code=404, detail="Session not found")
        layers = (payload or {}).get("layers") or {}
        write_export_status(
            base_dir,
            session_id,
            {"ok": True, "status": "EXPORTING", "progress": 5, "error": None},
        )
        queue.enqueue_export_job(
            session_id=session_id,
            layers=layers,
            storage_dir=str(base_dir),
            database_url=db_url,
            object_storage_url=s3_url,
            fallback_fn=_run_export_in_process,
        )
        return {"ok": True, "status": "EXPORTING", "progress": 5}

    @app.get("/api/sessions/{session_id}/export/video/status")
    def export_video_status(session_id: str) -> Dict[str, Any]:
        st_file = base_dir / session_id / "hud_export_status.json"
        if st_file.exists():
            return json.loads(st_file.read_text(encoding="utf-8"))
        out_mp4 = base_dir / session_id / "hud_export.mp4"
        if out_mp4.exists():
            return {
                "ok": True,
                "status": "READY",
                "progress": 100,
                "video_url": f"/api/sessions/{session_id}/export/video.mp4",
                "size_bytes": out_mp4.stat().st_size,
            }
        return {"ok": True, "status": "IDLE", "progress": 0}

    @app.get("/api/sessions/{session_id}/export/video.mp4")
    def download_export_video(session_id: str) -> FileResponse:
        out_mp4 = base_dir / session_id / "hud_export.mp4"
        if not out_mp4.exists() and storage.backend_name == "s3":
            s3_ref = f"s3://{getattr(storage, 'bucket', 'smashlog')}/sessions/{session_id}/hud_export.mp4"
            cached = storage.resolve_local_path(s3_ref)
            if cached and cached.exists():
                out_mp4 = cached
        if not out_mp4.exists():
            raise HTTPException(status_code=404, detail="Video HUD chưa được xuất")
        return FileResponse(str(out_mp4), media_type="video/mp4", filename=f"{session_id}_hud.mp4")

    return app


app = create_app()
