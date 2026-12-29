import copy
import functools
import json
import pathlib
import tempfile
import unittest
from fastapi.testclient import TestClient
from ai_core.pipeline import run_pipeline
from backend.analytics import compute_session_analytics
from backend.app import create_app
from tests.synthetic_helpers import detect_synthetic_players, detect_synthetic_shuttle


class TestSessionsCompareAndPdf(unittest.TestCase):
    def setUp(self) -> None:
        self.root = pathlib.Path(__file__).resolve().parent.parent
        self.mock_doc = json.loads((self.root / "fixtures" / "mock_match.json").read_text(encoding="utf-8"))

    def test_analytics_computes_group_a_b_and_preserves_null_speeds(self):
        doc = copy.deepcopy(self.mock_doc)
        for s in doc["shots"]:
            if s.get("shot_type") == "Smash":
                s["speed_kmh"] = None
                s["speed_confidence"] = 0.0

        res = compute_session_analytics(doc)
        self.assertEqual(res["score"], {"teamA": 1, "teamB": 0})
        self.assertEqual(res["streaks"]["max_streak_a"], 1)
        self.assertGreaterEqual(res["smash_count"], 1)
        self.assertIsNone(res["max_smash_kmh"], "Must return null when smash speed cannot be measured")
        self.assertIsNone(res["avg_smash_kmh"])
        self.assertGreater(res["total_distance_m"], 0.0)
        self.assertIsNotNone(res["attack_defense"]["attack_pct"])
        self.assertIn("confidence", res)

    def test_sessions_crud_compare_manual_edit_pdf_and_delete(self):
        syn_pipeline = functools.partial(
            run_pipeline,
            player_detector_fn=detect_synthetic_players,
            shuttle_detector_fn=detect_synthetic_shuttle,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(storage_dir=pathlib.Path(tmpdir), pipeline_fn=syn_pipeline)
            client = TestClient(app)

            # 1. Job completion automatically creates a session
            vid_bytes = (self.root / "fixtures" / "clips" / "synthetic_dev_01.mp4").read_bytes()
            calib_str = (self.root / "fixtures" / "labels" / "synthetic_dev_01.json").read_text(encoding="utf-8")
            job_res = client.post(
                "/api/jobs",
                files={"video": ("synthetic_dev_01.mp4", vid_bytes, "video/mp4")},
                data={"calib_json": calib_str, "run_sync": "1"},
            )
            self.assertEqual(job_res.status_code, 200)
            job_id = job_res.json()["job_id"]

            list_res = client.get("/api/sessions")
            self.assertEqual(list_res.status_code, 200)
            sessions = list_res.json()["sessions"]
            self.assertTrue(any(s["session_id"] == job_id for s in sessions))
            sess_entry = next(s for s in sessions if s["session_id"] == job_id)
            self.assertIn("thumbnail_url", sess_entry)
            thumb_res = client.get(f"/api/sessions/{job_id}/thumb.jpg")
            self.assertEqual(thumb_res.status_code, 200)
            self.assertEqual(thumb_res.headers.get("content-type"), "image/jpeg")
            self.assertTrue(thumb_res.content.startswith(b"\xff\xd8"))

            # 2. Save a second session for comparison
            doc2 = copy.deepcopy(self.mock_doc)
            doc2["match_id"] = "sess_mock_compare_02"
            save_res = client.post(
                "/api/sessions",
                json={
                    "session_id": "sess_cmp_2",
                    "title": "Buổi tập chiều Thứ 4",
                    "notes": "Tập đánh đôi",
                    "match": doc2,
                },
            )
            self.assertEqual(save_res.status_code, 200)
            self.assertEqual(save_res.json()["title"], "Buổi tập chiều Thứ 4")

            # 3. Search filter & manual edits (rally override + player rename)
            search_res = client.get("/api/sessions", params={"q": "Thứ 4"})
            self.assertEqual(len(search_res.json()["sessions"]), 1)

            patch_res = client.patch(
                "/api/sessions/sess_cmp_2",
                json={
                    "title": "Buổi tập Thứ 4 (Đã sửa)",
                    "player_names": {"p1": "Minh Anh"},
                    "rally_overrides": {"1": {"winner_team": "B", "end_reason": "unforced_error"}},
                },
            )
            self.assertEqual(patch_res.status_code, 200)
            patched = patch_res.json()
            self.assertEqual(patched["title"], "Buổi tập Thứ 4 (Đã sửa)")
            self.assertEqual(patched["summary"]["score"], {"teamA": 0, "teamB": 1})
            self.assertEqual(patched["summary"]["confidence"]["winner_error"], "Thủ công")

            match_res = client.get("/api/sessions/sess_cmp_2/match")
            self.assertEqual(match_res.status_code, 200)
            self.assertEqual(match_res.json()["players"][0]["name"], "Minh Anh")

            # 4. Compare 2 sessions
            bad_cmp = client.get("/api/sessions/compare", params={"ids": "sess_cmp_2"})
            self.assertEqual(bad_cmp.status_code, 422)

            cmp_res = client.get("/api/sessions/compare", params={"ids": f"{job_id},sess_cmp_2"})
            self.assertEqual(cmp_res.status_code, 200)
            cmp_data = cmp_res.json()
            self.assertEqual(cmp_data["count"], 2)
            self.assertIn("deltas", cmp_data["sessions"][1])

            # 5. Export real PDF via Playwright Chromium
            pdf_gen = client.post("/api/sessions/sess_cmp_2/report/pdf")
            self.assertEqual(pdf_gen.status_code, 200, msg=pdf_gen.text)
            self.assertGreater(pdf_gen.json()["size_bytes"], 1000)

            pdf_dl = client.get("/api/sessions/sess_cmp_2/report.pdf")
            self.assertEqual(pdf_dl.status_code, 200)
            self.assertEqual(pdf_dl.headers.get("content-type"), "application/pdf")
            self.assertTrue(pdf_dl.content.startswith(b"%PDF-"))

            # 6. Delete session cleans up everything
            del_res = client.delete("/api/sessions/sess_cmp_2")
            self.assertEqual(del_res.status_code, 200)
            self.assertEqual(client.get("/api/sessions/sess_cmp_2").status_code, 404)


if __name__ == "__main__":
    unittest.main()
