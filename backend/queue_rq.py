from __future__ import annotations
import os
import threading
from typing import Any, Callable, Dict, Optional, Tuple


class JobQueueClient:
    """Redis + RQ job queue client with local in-process fallback when REDIS_URL is unset."""

    def __init__(
        self,
        redis_url: Optional[str] = None,
        queue_name: Optional[str] = None,
        rq_queue: Any = None,
        redis_client: Any = None,
    ) -> None:
        raw_url = redis_url if redis_url is not None else os.environ.get("REDIS_URL", "")
        self.redis_url = raw_url.strip()
        self.queue_name = (queue_name or os.environ.get("RQ_QUEUE_NAME", "badminton-ai")).strip()
        self.job_timeout_sec = int(os.environ.get("RQ_JOB_TIMEOUT_SEC", "1800"))
        self._redis: Any = redis_client
        self._rq_queue: Any = rq_queue

        if self._rq_queue is None and self.redis_url:
            import redis
            from rq import Queue

            if self._redis is None:
                self._redis = redis.Redis.from_url(self.redis_url, socket_connect_timeout=3)
            self._rq_queue = Queue(self.queue_name, connection=self._redis)

        self.is_rq = self._rq_queue is not None

    @property
    def backend_name(self) -> str:
        return "redis-rq" if self.is_rq else "in-process"

    @property
    def redis_client(self) -> Any:
        return self._redis

    def enqueue_video_job(
        self,
        job_id: str,
        storage_dir: str,
        database_url: str = "",
        object_storage_url: str = "",
        fallback_fn: Optional[Callable[[str], None]] = None,
        run_sync: bool = False,
    ) -> str:
        if run_sync:
            if fallback_fn is not None:
                fallback_fn(job_id)
            return job_id

        if self.is_rq:
            from rq import Retry

            rq_job = self._rq_queue.enqueue(
                "backend.worker.process_video_job",
                job_id,
                storage_dir,
                database_url,
                self.redis_url,
                object_storage_url,
                job_id=job_id,
                job_timeout=self.job_timeout_sec,
                result_ttl=86400,
                failure_ttl=86400,
                retry=Retry(max=2, interval=[10, 30]),
            )
            return str(getattr(rq_job, "id", job_id))

        if fallback_fn is not None:
            threading.Thread(target=fallback_fn, args=(job_id,), daemon=True).start()
        return job_id

    def enqueue_export_job(
        self,
        session_id: str,
        layers: Dict[str, bool],
        storage_dir: str,
        database_url: str = "",
        object_storage_url: str = "",
        fallback_fn: Optional[Callable[[str, Dict[str, bool]], None]] = None,
    ) -> str:
        export_job_id = f"export_{session_id}"
        if self.is_rq:
            rq_job = self._rq_queue.enqueue(
                "backend.worker.export_hud_video_job",
                session_id,
                layers,
                storage_dir,
                database_url,
                self.redis_url,
                object_storage_url,
                job_id=export_job_id,
                job_timeout=900,
                result_ttl=3600,
                failure_ttl=3600,
            )
            return str(getattr(rq_job, "id", export_job_id))

        if fallback_fn is not None:
            threading.Thread(target=fallback_fn, args=(session_id, layers), daemon=True).start()
        return export_job_id

    def cancel_job(self, job_id: str) -> None:
        if self._redis is not None:
            try:
                self._redis.set(f"smashlog:job:{job_id}:cancelled", "1", ex=3600)
            except Exception:
                pass
        if self.is_rq:
            try:
                if hasattr(self._rq_queue, "fetch_job"):
                    rq_job = self._rq_queue.fetch_job(job_id)
                else:
                    from rq.job import Job

                    rq_job = Job.fetch(job_id, connection=self._redis)
                if rq_job is not None:
                    rq_job.cancel()
            except Exception:
                pass

    def get_live_progress(self, job_id: str) -> Optional[Dict[str, Any]]:
        if self._redis is None:
            return None
        try:
            raw = self._redis.hgetall(f"smashlog:job:{job_id}")
            if not raw:
                return None
            out: Dict[str, Any] = {}
            for k, v in raw.items():
                ks = k.decode("utf-8") if isinstance(k, bytes) else str(k)
                vs = v.decode("utf-8") if isinstance(v, bytes) else str(v)
                out[ks] = vs
            return out
        except Exception:
            return None

    def queue_depth(self) -> int:
        if not self.is_rq:
            return 0
        try:
            return int(len(self._rq_queue))
        except Exception:
            return 0

    def ping(self) -> Tuple[bool, str]:
        if not self.is_rq:
            return True, "in-process"
        try:
            if self._redis is not None:
                self._redis.ping()
            return True, "redis-rq"
        except Exception as exc:
            return False, str(exc)
