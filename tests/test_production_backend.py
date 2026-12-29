from __future__ import annotations
import base64
import functools
import hashlib
import hmac
import json
import pathlib
import tempfile
import time
import unittest
from fastapi.testclient import TestClient
from ai_core.pipeline import run_pipeline
from backend.app import create_app
from backend.db import DatabaseBackend, translate_sql
from backend.queue_rq import JobQueueClient
from backend.security import SlidingWindowRateLimiter, verify_hs256_jwt
from backend.storage import LocalStorageBackend, S3StorageBackend
from tests.synthetic_helpers import detect_synthetic_players, detect_synthetic_shuttle


class _FakeBody:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.buckets: set[str] = set()

    def head_bucket(self, Bucket: str) -> None:
        if Bucket not in self.buckets:
            raise RuntimeError("NoSuchBucket")

    def create_bucket(self, Bucket: str) -> None:
        self.buckets.add(Bucket)

    def upload_file(self, filename: str, Bucket: str, Key: str, ExtraArgs=None) -> None:
        self.objects[(Bucket, Key)] = pathlib.Path(filename).read_bytes()

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType=None) -> None:
        self.objects[(Bucket, Key)] = bytes(Body)

    def get_object(self, Bucket: str, Key: str):
        return {"Body": _FakeBody(self.objects[(Bucket, Key)])}

    def head_object(self, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise RuntimeError("404")
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)

    def list_objects_v2(self, Bucket: str, Prefix: str) -> dict:
        contents = [{"Key": k} for (b, k) in self.objects if b == Bucket and k.startswith(Prefix)]
        return {"Contents": contents}

    def delete_objects(self, Bucket: str, Delete: dict) -> None:
        for obj in Delete.get("Objects") or []:
            self.objects.pop((Bucket, obj["Key"]), None)


class _FakeRqJob:
    def __init__(self, jid: str) -> None:
        self.id = jid
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class _FakeRqQueue:
    def __init__(self) -> None:
        self.enqueued: list[dict] = []
        self.jobs: dict[str, _FakeRqJob] = {}

    def enqueue(self, func_path, *args, **kwargs):
        jid = str(kwargs.get("job_id") or "fake_1")
        job = _FakeRqJob(jid)
        self.jobs[jid] = job
        self.enqueued.append({"func": func_path, "args": args, "kwargs": kwargs})
        return job

    def fetch_job(self, job_id: str):
        return self.jobs.get(job_id)

    def __len__(self) -> int:
        return len(self.enqueued)


class _FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.hashes: dict[str, dict[str, str]] = {}

    def set(self, key: str, val: str, ex=None) -> None:
        self.kv[key] = str(val)

    def get(self, key: str):
        return self.kv.get(key)

    def hgetall(self, key: str):
        return dict(self.hashes.get(key, {}))

    def ping(self) -> bool:
        return True


def _make_hs256_jwt(payload: dict, secret: str) -> str:
    def _b64(obj: bytes) -> str:
        return base64.urlsafe_b64encode(obj).rstrip(b"=").decode("ascii")

    h = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    p = _b64(json.dumps(payload).encode("utf-8"))
    sig = hmac.new(secret.encode("utf-8"), f"{h}.{p}".encode("ascii"), hashlib.sha256).digest()
    return f"{h}.{p}.{_b64(sig)}"


class TestProductionBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.root = pathlib.Path(__file__).resolve().parent.parent

    def test_translate_sql_and_legacy_sqlite_migration(self):
        self.assertEqual(
            translate_sql("SELECT * FROM jobs WHERE job_id = ? AND status != '?'", is_postgres=True),
            "SELECT * FROM jobs WHERE job_id = %s AND status != '?'",
        )
        self.assertEqual(
            translate_sql("SELECT * FROM jobs WHERE job_id = ?", is_postgres=False),
            "SELECT * FROM jobs WHERE job_id = ?",
        )

        import sqlite3

        with tempfile.TemporaryDirectory() as tmp:
            db_path = pathlib.Path(tmp) / "jobs.sqlite"
            # Seed legacy 8-column jobs table
            raw = sqlite3.connect(str(db_path))
            raw.execute(
                """
                CREATE TABLE jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    progress_pct INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT DEFAULT '',
                    video_path TEXT NOT NULL,
                    browser_video_path TEXT NOT NULL,
                    calib_json TEXT NOT NULL,
                    match_json_path TEXT NOT NULL
                )
                """
            )
            raw.commit()
            raw.close()

            db = DatabaseBackend(sqlite_path=db_path)
            ok, backend_name = db.ping()
            self.assertTrue(ok)
            self.assertEqual(backend_name, "sqlite")
            with db.connect() as conn:
                cols = {r["name"] for r in conn.fetchall("PRAGMA table_info(jobs)")}
            for col in ("message", "session_id", "draft_id", "title", "rq_job_id", "created_at", "updated_at"):
                self.assertIn(col, cols)

    def test_local_and_mocked_s3_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            local = LocalStorageBackend(base / "local")
            src = base / "sample.txt"
            src.write_bytes(b"smashlog-data")
            ref = local.put_file("sessions/s1/sample.txt", src)
            self.assertTrue(local.exists(ref))
            self.assertEqual(local.get_bytes(ref), b"smashlog-data")
            local.delete_prefix("sessions/s1")
            self.assertFalse(local.exists(ref))

            fake_client = _FakeS3Client()
            fake_client.create_bucket("smashlog-test")
            s3 = S3StorageBackend(
                endpoint_url="http://minio:9000",
                access_key="key",
                secret_key="sec",
                bucket="smashlog-test",
                cache_dir=base / "s3cache",
                s3_client=fake_client,
            )
            ok, info = s3.ping()
            self.assertTrue(ok)
            self.assertEqual(info, "s3:smashlog-test")
            s3_ref = s3.put_file("sessions/s1/match.json", src, "application/json")
            self.assertEqual(s3_ref, "s3://smashlog-test/sessions/s1/match.json")
            self.assertTrue(s3.exists(s3_ref))
            self.assertEqual(s3.get_bytes(s3_ref), b"smashlog-data")
            cached = s3.resolve_local_path(s3_ref)
            self.assertIsNotNone(cached)
            self.assertEqual(cached.read_bytes(), b"smashlog-data")
            s3.delete_prefix("sessions/s1/")
            self.assertFalse(s3.exists(s3_ref))

    def test_rq_queue_client_enqueue_retry_and_cancel(self):
        fake_q = _FakeRqQueue()
        fake_redis = _FakeRedis()
        client = JobQueueClient(rq_queue=fake_q, redis_client=fake_redis)
        self.assertTrue(client.is_rq)
        self.assertEqual(client.backend_name, "redis-rq")

        jid = client.enqueue_video_job("job_abc", "/tmp/store", "postgresql://db", "http://minio:9000")
        self.assertEqual(jid, "job_abc")
        self.assertEqual(len(fake_q.enqueued), 1)
        call = fake_q.enqueued[0]
        self.assertEqual(call["func"], "backend.worker.process_video_job")
        self.assertEqual(call["kwargs"]["job_timeout"], client.job_timeout_sec)
        self.assertIsNotNone(call["kwargs"]["retry"])
        self.assertEqual(call["kwargs"]["retry"].max, 2)

        client.cancel_job("job_abc")
        self.assertEqual(fake_redis.get("smashlog:job:job_abc:cancelled"), "1")
        self.assertTrue(fake_q.jobs["job_abc"].cancelled)

    def test_rate_limiter_and_optional_auth_and_hs256_jwt(self):
        secret = "test_secret_123"
        valid_jwt = _make_hs256_jwt({"sub": "u1", "exp": time.time() + 3600}, secret)
        expired_jwt = _make_hs256_jwt({"sub": "u1", "exp": time.time() - 60}, secret)
        self.assertTrue(verify_hs256_jwt(valid_jwt, secret))
        self.assertFalse(verify_hs256_jwt(expired_jwt, secret))
        self.assertFalse(verify_hs256_jwt(valid_jwt, "wrong_secret"))

        with tempfile.TemporaryDirectory() as tmp:
            limiter = SlidingWindowRateLimiter(
                limits={"upload": (2, 60), "process": (5, 60), "export": (5, 60), "default": (20, 60)},
                enabled=True,
            )
            app = create_app(
                storage_dir=pathlib.Path(tmp),
                auth_required=True,
                api_auth_token="secret-tok",
                rate_limiter=limiter,
            )
            c = TestClient(app)

            # Health stays open even when auth is enabled
            health = c.get("/api/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["ok"])

            # Mutating routes require Bearer or X-API-Key
            no_auth = c.post("/api/sessions", json={"match": {}})
            self.assertEqual(no_auth.status_code, 401)
            bad_auth = c.post("/api/sessions", json={"match": {}}, headers={"Authorization": "Bearer wrong"})
            self.assertEqual(bad_auth.status_code, 401)

            # Valid auth passes and triggers upload validation (422 for fake bytes)
            ok_h = {"Authorization": "Bearer secret-tok"}
            r1 = c.post("/api/upload-video?ext=.mp4", content=b"not a real video file", headers=ok_h)
            self.assertEqual(r1.status_code, 422)
            r2 = c.post("/api/upload-video?ext=.mp4", content=b"still not a video", headers={"X-API-Key": "secret-tok"})
            self.assertEqual(r2.status_code, 422)
            # 3rd request within window hits rate limit 429
            r3 = c.post("/api/upload-video?ext=.mp4", content=b"third", headers=ok_h)
            self.assertEqual(r3.status_code, 429)
            self.assertIn("retry-after", {k.lower() for k in r3.headers.keys()})

    def test_frontend_parity_upload_process_status_and_cancel(self):
        syn_pipeline = functools.partial(
            run_pipeline,
            player_detector_fn=detect_synthetic_players,
            shuttle_detector_fn=detect_synthetic_shuttle,
        )

        def _fake_probe(video_path, mode="auto", custom_frame=None, max_frames=0, codec="h264", transcoded=False):
            return {
                "ok": True,
                "mode": "doubles",
                "auto_detected_mode": True,
                "width": 640,
                "height": 360,
                "fps": 30.0,
                "frames": 30,
                "durationSec": 1.0,
                "transcoded": transcoded,
                "codec": codec,
                "calib_points": [],
                "fallback_manual": False,
                "best_frame_idx": 0,
                "anchor_frame_idx": 0,
                "detection_score": 1.0,
                "initial_players": [],
            }

        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(
                storage_dir=pathlib.Path(tmp),
                pipeline_fn=syn_pipeline,
                auto_setup_fn=_fake_probe,
                auth_required=False,
            )
            c = TestClient(app)

            self.assertEqual(c.get("/api/match").json(), {"empty": True})
            sys_st = c.get("/api/system-status").json()
            self.assertTrue(sys_st["ok"])
            self.assertEqual(sys_st["db_backend"], "sqlite")
            self.assertEqual(sys_st["storage_backend"], "local")

            # Corrupt upload rejected with 422
            bad_up = c.post("/api/upload-video?ext=.mp4", content=b"garbage_bytes")
            self.assertEqual(bad_up.status_code, 422)

            # Valid synthetic clip upload succeeds
            vid_bytes = (self.root / "fixtures" / "clips" / "synthetic_dev_01.mp4").read_bytes()
            up_res = c.post("/api/upload-video?ext=.mp4", content=vid_bytes)
            self.assertEqual(up_res.status_code, 200, msg=up_res.text)
            up_data = up_res.json()
            self.assertIn("initial_players", up_data)
            self.assertFalse(up_data["fallback_manual"])
            draft_id = up_data["draft_id"]

            # Active draft video served cleanly
            vid_dl = c.get(f"/uploaded_input.mp4?draft={draft_id}")
            self.assertEqual(vid_dl.status_code, 200)

            # Start processing & poll until COMPLETED
            proc_res = c.post(
                "/api/process",
                json={"draft_id": draft_id, "mode": "doubles", "max_frames": 30, "calib_points": [], "initial_players": []},
            )
            self.assertEqual(proc_res.status_code, 200)
            job_id = proc_res.json()["job_id"]

            final_st = None
            for _ in range(60):
                st = c.get(f"/api/process-status?job_id={job_id}").json()
                if st["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
                    final_st = st
                    break
                time.sleep(0.2)
            self.assertIsNotNone(final_st)
            self.assertEqual(final_st["status"], "COMPLETED", msg=str(final_st))
            self.assertIn("match", final_st)
            self.assertEqual(final_st["match"]["schema_version"], "2.0")

            # Chunked upload endpoint smoke
            ch = c.post("/api/upload-chunk?id=test_chunk&index=0&total=1&ext=.mp4", content=vid_bytes)
            self.assertEqual(ch.status_code, 200)
            comp = c.post("/api/upload-complete", json={"id": "test_chunk", "total": 1, "ext": ".mp4"})
            self.assertEqual(comp.status_code, 200)

    def test_pipeline_timings_instrumentation(self):
        calib = json.loads((self.root / "fixtures" / "labels" / "synthetic_dev_02.json").read_text(encoding="utf-8"))
        timings: dict = {}
        run_pipeline(
            self.root / "fixtures" / "clips" / "synthetic_dev_02.mp4",
            calib,
            player_detector_fn=detect_synthetic_players,
            shuttle_detector_fn=detect_synthetic_shuttle,
            timings_out=timings,
        )
        for key in (
            "court_auto_sec",
            "yolo_pose_sec",
            "stitch_smooth_sec",
            "tracknet_sec",
            "shots_metrics_sec",
            "total_pipeline_sec",
            "realtime_ratio",
        ):
            self.assertIn(key, timings)
            self.assertGreaterEqual(float(timings[key]), 0.0)


if __name__ == "__main__":
    unittest.main()
