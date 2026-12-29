from __future__ import annotations
import argparse
import datetime as dt
import json
import pathlib
import sys
import uuid
from typing import Any, Dict, List, Optional
from backend.analytics import apply_session_edits, compute_session_analytics
from backend.db import DatabaseBackend
from backend.storage import StorageBackend, create_storage_backend


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _pick_thumbnail_frame(match_doc: Optional[Dict[str, Any]]) -> int:
    """Choose a representative full-court action frame (preferring a mid-rally Smash or third shot)."""
    if not isinstance(match_doc, dict):
        return 0
    start_f = int((match_doc.get("video") or {}).get("start_frame", 0) or 0)
    shots = match_doc.get("shots") or []
    if shots:
        chosen = next((s for s in shots if s.get("shot_type") == "Smash"), shots[len(shots) // 3])
        return max(0, start_f + int(chosen.get("frame", 0) or 0))
    frames = match_doc.get("frames") or []
    return max(0, start_f + (len(frames) // 3))


def render_fallback_thumbnail(out_jpg: pathlib.Path, title: str = "") -> pathlib.Path:
    """Render a clean 480x270 badminton court preview JPEG when source video is absent."""
    import cv2
    import numpy as np

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    w, h = 480, 270
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:, :] = (28, 36, 30)

    pts = np.array([[135, 52], [345, 52], [418, 224], [62, 224]], dtype=np.int32)
    cv2.fillPoly(canvas, [pts], (48, 92, 62))
    cv2.polylines(canvas, [pts], True, (220, 242, 226), 2, cv2.LINE_AA)
    cv2.line(canvas, (101, 132), (379, 132), (180, 238, 252), 2, cv2.LINE_AA)
    cv2.line(canvas, (240, 52), (240, 224), (200, 232, 208), 1, cv2.LINE_AA)
    for (px, py), col in (
        ((185, 178), (235, 99, 37)),
        ((295, 182), (11, 158, 245)),
        ((192, 92), (153, 72, 236)),
        ((288, 90), (246, 92, 139)),
    ):
        cv2.circle(canvas, (px, py), 8, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 8, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_jpg), canvas, [cv2.IMWRITE_JPEG_QUALITY, 86])
    return out_jpg


def extract_video_thumbnail(
    video_path: Optional[pathlib.Path],
    out_jpg: pathlib.Path,
    target_frame: int = 0,
    title: str = "",
) -> pathlib.Path:
    """Extract a bright 480x270 JPEG frame thumbnail from video_path (or court fallback)."""
    import cv2

    if not video_path or not video_path.exists():
        return render_fallback_thumbnail(out_jpg, title=title)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return render_fallback_thumbnail(out_jpg, title=title)

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        seek_candidates = []
        if target_frame > 0:
            seek_candidates.append(min(max(0, total_frames - 1), target_frame) if total_frames > 0 else target_frame)
        if total_frames > 10:
            seek_candidates.extend([int(total_frames * 0.35), int(total_frames * 0.55), 0])
        else:
            seek_candidates.append(0)

        picked_frame = None
        for idx in seek_candidates:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx if idx > 0 else 0)
            ok, fr = cap.read()
            if not ok or fr is None or fr.size == 0:
                continue
            picked_frame = fr
            if float(fr.mean()) > 12.0:
                break

        if picked_frame is None:
            return render_fallback_thumbnail(out_jpg, title=title)

        fh, fw = picked_frame.shape[:2]
        target_w, target_h = 480, 270
        scale = max(target_w / max(1, fw), target_h / max(1, fh))
        rw, rh = max(target_w, int(round(fw * scale))), max(target_h, int(round(fh * scale)))
        resized = cv2.resize(picked_frame, (rw, rh), interpolation=cv2.INTER_AREA)
        x0 = max(0, (rw - target_w) // 2)
        y0 = max(0, (rh - target_h) // 2)
        cropped = resized[y0 : y0 + target_h, x0 : x0 + target_w]

        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_jpg), cropped, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return out_jpg
    finally:
        cap.release()


class SessionStore:
    """Dual-mode session repository (PostgreSQL/SQLite + S3/LocalStorage) with manual overrides."""

    def __init__(
        self,
        base_dir: pathlib.Path,
        db: Optional[DatabaseBackend] = None,
        storage: Optional[StorageBackend] = None,
    ) -> None:
        self.base_dir = pathlib.Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "jobs.sqlite"
        self.db = db or DatabaseBackend(sqlite_path=self.db_path)
        self.storage = storage or create_storage_backend(self.base_dir)

    def _is_ref_present(self, ref: Optional[str]) -> bool:
        if not ref:
            return False
        return self.storage.exists(str(ref))

    def save_session(
        self,
        match_doc: Dict[str, Any],
        title: Optional[str] = None,
        notes: str = "",
        played_at: Optional[str] = None,
        session_id: Optional[str] = None,
        video_path: Optional[pathlib.Path] = None,
        browser_video_path: Optional[pathlib.Path] = None,
        match_json_path: Optional[pathlib.Path] = None,
    ) -> Dict[str, Any]:
        sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        sess_dir = self.base_dir / sid
        sess_dir.mkdir(parents=True, exist_ok=True)

        m_path = match_json_path or (sess_dir / "match.json")
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(match_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        thumb_src = None
        for candidate in (
            browser_video_path,
            video_path,
            sess_dir / "browser.mp4",
            sess_dir / "input.mp4",
        ):
            if candidate and candidate.exists():
                thumb_src = candidate
                break
        thumb_frame = _pick_thumbnail_frame(match_doc)
        thumb_local = sess_dir / "thumb.jpg"
        try:
            extract_video_thumbnail(thumb_src, thumb_local, target_frame=thumb_frame, title=title or "")
        except Exception:
            pass

        match_ref = str(m_path)
        video_ref = str(video_path or "")
        browser_ref = str(browser_video_path or "")
        if self.storage.backend_name == "s3":
            match_ref = self.storage.put_file(f"sessions/{sid}/match.json", m_path, "application/json")
            if video_path and video_path.exists():
                video_ref = self.storage.put_file(f"sessions/{sid}/input.mp4", video_path, "video/mp4")
            if browser_video_path and browser_video_path.exists():
                browser_ref = self.storage.put_file(f"sessions/{sid}/browser.mp4", browser_video_path, "video/mp4")
            if thumb_local.exists():
                self.storage.put_file(f"sessions/{sid}/thumb.jpg", thumb_local, "image/jpeg")

        now = _utc_now_iso()
        mode = str(match_doc.get("court", {}).get("mode") or "doubles")
        default_title = title or f"Buổi tập {now[:10]} ({'Đôi' if mode == 'doubles' else 'Đơn'})"
        summary = compute_session_analytics(match_doc, edits={})

        with self.db.connect() as conn:
            existing = conn.fetchone(
                "SELECT created_at, edits_json FROM sessions WHERE session_id = ?", (sid,)
            )
            created_at = existing["created_at"] if existing else now
            edits_json = existing["edits_json"] if existing else "{}"
            if existing:
                edits = json.loads(edits_json or "{}")
                summary = compute_session_analytics(match_doc, edits=edits)
                conn.execute(
                    """
                    UPDATE sessions
                    SET title = ?, notes = ?, played_at = ?, mode = ?, status = 'COMPLETED',
                        video_path = ?, browser_video_path = ?, match_json_path = ?,
                        summary_json = ?, pdf_path = '', updated_at = ?
                    WHERE session_id = ?
                    """,
                    (
                        title or default_title,
                        notes,
                        played_at or now,
                        mode,
                        video_ref,
                        browser_ref,
                        match_ref,
                        json.dumps(summary, ensure_ascii=False),
                        now,
                        sid,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, title, notes, played_at, mode, status,
                        video_path, browser_video_path, match_json_path,
                        summary_json, edits_json, pdf_path, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, 'COMPLETED', ?, ?, ?, ?, '{}', '', ?, ?)
                    """,
                    (
                        sid,
                        default_title,
                        notes,
                        played_at or now,
                        mode,
                        video_ref,
                        browser_ref,
                        match_ref,
                        json.dumps(summary, ensure_ascii=False),
                        created_at,
                        now,
                    ),
                )
            conn.commit()
        return self.get_session(sid)

    def _row_to_dict(self, row: Dict[str, Any]) -> Dict[str, Any]:
        sid = str(row["session_id"])
        return {
            "session_id": sid,
            "title": row["title"],
            "notes": row["notes"],
            "played_at": row["played_at"],
            "mode": row["mode"],
            "status": row["status"],
            "has_video": bool(
                self._is_ref_present(row.get("browser_video_path"))
                or self._is_ref_present(row.get("video_path"))
            ),
            "thumbnail_url": f"/api/sessions/{sid}/thumb.jpg",
            "summary": json.loads(row["summary_json"] or "{}"),
            "edits": json.loads(row["edits_json"] or "{}"),
            "has_pdf": self._is_ref_present(row.get("pdf_path")),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def resolve_video_path(self, session_id: str) -> Optional[pathlib.Path]:
        row = self.get_raw_row(session_id)
        if not row:
            return None
        for col in ("browser_video_path", "video_path"):
            ref = str(row.get(col) or "")
            if ref:
                resolved = self.storage.resolve_local_path(ref)
                if resolved and resolved.exists():
                    return resolved
        return None

    def resolve_pdf_path(self, session_id: str) -> Optional[pathlib.Path]:
        row = self.get_raw_row(session_id)
        if not row or not row.get("pdf_path"):
            return None
        resolved = self.storage.resolve_local_path(str(row["pdf_path"]))
        return resolved if resolved and resolved.exists() else None

    def ensure_thumbnail(self, session_id: str) -> Optional[pathlib.Path]:
        row = self.get_raw_row(session_id)
        if not row:
            return None
        sess_dir = self.base_dir / session_id
        thumb_path = sess_dir / "thumb.jpg"
        if thumb_path.exists() and thumb_path.stat().st_size > 0:
            return thumb_path
        if self.storage.backend_name == "s3":
            s3_thumb = f"sessions/{session_id}/thumb.jpg"
            if self.storage.exists(f"s3://{getattr(self.storage, 'bucket', 'smashlog')}/{s3_thumb}"):
                cached = self.storage.resolve_local_path(f"s3://{getattr(self.storage, 'bucket', 'smashlog')}/{s3_thumb}")
                if cached and cached.exists():
                    return cached

        vid_src: Optional[pathlib.Path] = self.resolve_video_path(session_id)
        if vid_src is None:
            for cand in (sess_dir / "browser.mp4", sess_dir / "input.mp4"):
                if cand.exists():
                    vid_src = cand
                    break
        start_f = 0
        try:
            doc = self.get_session_match(session_id)
            start_f = _pick_thumbnail_frame(doc)
        except Exception:
            start_f = 0
        out = extract_video_thumbnail(vid_src, thumb_path, target_frame=start_f, title=row["title"])
        if self.storage.backend_name == "s3" and out.exists():
            self.storage.put_file(f"sessions/{session_id}/thumb.jpg", out, "image/jpeg")
        return out

    def list_sessions(self, mode: Optional[str] = None, query: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM sessions"
        clauses: List[str] = []
        params: List[Any] = []
        if mode in ("singles", "doubles"):
            clauses.append("mode = ?")
            params.append(mode)
        if query and query.strip():
            clauses.append("(LOWER(title) LIKE ? OR LOWER(notes) LIKE ?)")
            q_like = f"%{query.strip().lower()}%"
            params.extend([q_like, q_like])
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY played_at DESC, created_at DESC"

        with self.db.connect() as conn:
            rows = conn.fetchall(sql, params)
        return [self._row_to_dict(r) for r in rows]

    def get_raw_row(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self.db.connect() as conn:
            return conn.fetchone("SELECT * FROM sessions WHERE session_id = ?", (session_id,))

    def get_session(self, session_id: str) -> Dict[str, Any]:
        row = self.get_raw_row(session_id)
        if not row:
            raise KeyError(f"Session not found: {session_id}")
        return self._row_to_dict(row)

    def get_session_match(self, session_id: str) -> Dict[str, Any]:
        row = self.get_raw_row(session_id)
        if not row:
            raise KeyError(f"Session not found: {session_id}")
        m_ref = str(row["match_json_path"])
        m_path = self.storage.resolve_local_path(m_ref)
        if not m_path or not m_path.exists():
            raise FileNotFoundError(f"Match JSON missing for {session_id}")
        raw_doc = json.loads(m_path.read_text(encoding="utf-8"))
        edits = json.loads(row["edits_json"] or "{}")
        return apply_session_edits(raw_doc, edits)

    def update_session_edits(self, session_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        row = self.get_raw_row(session_id)
        if not row:
            raise KeyError(f"Session not found: {session_id}")

        edits = json.loads(row["edits_json"] or "{}")
        title = str(patch["title"]).strip() if patch.get("title") is not None else row["title"]
        notes = str(patch["notes"]) if patch.get("notes") is not None else row["notes"]
        played_at = str(patch["played_at"]) if patch.get("played_at") is not None else row["played_at"]

        for key in ("player_names", "rally_overrides", "score_override"):
            if key in patch and patch[key] is not None:
                if key == "rally_overrides" and isinstance(edits.get("rally_overrides"), dict) and isinstance(patch[key], dict):
                    merged = dict(edits["rally_overrides"])
                    merged.update(patch[key])
                    edits["rally_overrides"] = merged
                else:
                    edits[key] = patch[key]

        m_path = self.storage.resolve_local_path(str(row["match_json_path"]))
        if not m_path or not m_path.exists():
            raise FileNotFoundError(f"Match JSON missing for {session_id}")
        raw_doc = json.loads(m_path.read_text(encoding="utf-8"))
        summary = compute_session_analytics(raw_doc, edits=edits)
        now = _utc_now_iso()

        if row.get("pdf_path"):
            self.storage.delete(str(row["pdf_path"]))

        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, notes = ?, played_at = ?, edits_json = ?, summary_json = ?,
                    pdf_path = '', updated_at = ?
                WHERE session_id = ?
                """,
                (
                    title,
                    notes,
                    played_at,
                    json.dumps(edits, ensure_ascii=False),
                    json.dumps(summary, ensure_ascii=False),
                    now,
                    session_id,
                ),
            )
            conn.commit()
        return self.get_session(session_id)

    def set_pdf_path(self, session_id: str, pdf_path: pathlib.Path) -> str:
        pdf_ref = str(pdf_path)
        if self.storage.backend_name == "s3" and pdf_path.exists():
            pdf_ref = self.storage.put_file(f"sessions/{session_id}/report.pdf", pdf_path, "application/pdf")
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE sessions SET pdf_path = ?, updated_at = ? WHERE session_id = ?",
                (pdf_ref, _utc_now_iso(), session_id),
            )
            conn.commit()
        return pdf_ref

    def compare_sessions(self, session_ids: List[str]) -> Dict[str, Any]:
        items = [self.get_session(sid) for sid in session_ids]
        series: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            s = item["summary"]
            prev = items[idx - 1]["summary"] if idx > 0 else None

            def _delta(cur_val: Optional[float], prev_val: Optional[float]) -> Optional[float]:
                if cur_val is None or prev_val is None:
                    return None
                return round(float(cur_val) - float(prev_val), 2)

            series.append(
                {
                    "session_id": item["session_id"],
                    "title": item["title"],
                    "played_at": item["played_at"],
                    "mode": item["mode"],
                    "score": s.get("score"),
                    "duration_sec": s.get("duration_sec"),
                    "rallies_count": s.get("rallies_count", 0),
                    "shots_count": s.get("shots_count", 0),
                    "avg_shots_per_rally": s.get("avg_shots_per_rally", 0),
                    "smash_count": s.get("smash_count", 0),
                    "max_smash_kmh": s.get("max_smash_kmh"),
                    "total_distance_m": s.get("total_distance_m", 0.0),
                    "max_player_speed_mps": s.get("max_player_speed_mps", 0.0),
                    "attack_pct": (s.get("attack_defense") or {}).get("attack_pct"),
                    "deltas": {
                        "total_distance_m": _delta(s.get("total_distance_m"), prev.get("total_distance_m") if prev else None),
                        "max_smash_kmh": _delta(s.get("max_smash_kmh"), prev.get("max_smash_kmh") if prev else None),
                        "avg_shots_per_rally": _delta(s.get("avg_shots_per_rally"), prev.get("avg_shots_per_rally") if prev else None),
                        "smash_count": _delta(s.get("smash_count"), prev.get("smash_count") if prev else None),
                    },
                }
            )
        return {"sessions": series, "count": len(series)}

    def delete_session(self, session_id: str) -> Dict[str, Any]:
        row = self.get_raw_row(session_id)
        if not row:
            raise KeyError(f"Session not found: {session_id}")
        (self.base_dir / session_id / "thumb.jpg").unlink(missing_ok=True)
        for key in ("video_path", "browser_video_path", "match_json_path", "pdf_path"):
            raw_p = row.get(key)
            if raw_p:
                self.storage.delete(str(raw_p))
        if self.storage.backend_name == "s3":
            self.storage.delete_prefix(f"sessions/{session_id}/")
        with self.db.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()
        return {"deleted": session_id}


def _cli() -> int:
    parser = argparse.ArgumentParser(description="CLI bridge for SessionStore")
    parser.add_argument("--storage-dir", required=True)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list")
    p_list.add_argument("--mode", default=None)
    p_list.add_argument("--q", default=None)

    p_save = sub.add_parser("save")
    p_save.add_argument("--match-json", required=True)
    p_save.add_argument("--title", default=None)
    p_save.add_argument("--notes", default="")
    p_save.add_argument("--session-id", default=None)
    p_save.add_argument("--video-path", default="")

    p_get = sub.add_parser("get")
    p_get.add_argument("session_id")
    p_get.add_argument("--with-match", action="store_true")

    p_patch = sub.add_parser("patch")
    p_patch.add_argument("session_id")
    p_patch.add_argument("--json", required=True)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--ids", required=True)

    p_del = sub.add_parser("delete")
    p_del.add_argument("session_id")

    p_thumb = sub.add_parser("thumb")
    p_thumb.add_argument("session_id")

    args = parser.parse_args()
    store = SessionStore(pathlib.Path(args.storage_dir))

    if args.cmd == "list":
        print(json.dumps({"sessions": store.list_sessions(mode=args.mode, query=args.q)}, ensure_ascii=False))
    elif args.cmd == "save":
        doc = json.loads(pathlib.Path(args.match_json).read_text(encoding="utf-8"))
        vp = pathlib.Path(args.video_path) if args.video_path else None
        out = store.save_session(doc, title=args.title, notes=args.notes, session_id=args.session_id, browser_video_path=vp)
        print(json.dumps(out, ensure_ascii=False))
    elif args.cmd == "get":
        sess = store.get_session(args.session_id)
        if args.with_match:
            sess["match"] = store.get_session_match(args.session_id)
        print(json.dumps(sess, ensure_ascii=False))
    elif args.cmd == "patch":
        out = store.update_session_edits(args.session_id, json.loads(args.json))
        print(json.dumps(out, ensure_ascii=False))
    elif args.cmd == "compare":
        ids = [x.strip() for x in args.ids.split(",") if x.strip()]
        print(json.dumps(store.compare_sessions(ids), ensure_ascii=False))
    elif args.cmd == "delete":
        print(json.dumps(store.delete_session(args.session_id), ensure_ascii=False))
    elif args.cmd == "thumb":
        tp = store.ensure_thumbnail(args.session_id)
        print(json.dumps({"path": str(tp) if tp else None}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
