from __future__ import annotations
import argparse
import contextlib
import datetime as dt
import json
import pathlib
import sqlite3
import sys
import uuid
from typing import Any, Dict, Iterator, List, Optional
from backend.analytics import apply_session_edits, compute_session_analytics


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


class SessionStore:
    """SQLite-backed multi-session repository with non-destructive manual overrides."""

    def __init__(self, base_dir: pathlib.Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "jobs.sqlite"
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    played_at TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'doubles',
                    status TEXT NOT NULL DEFAULT 'COMPLETED',
                    video_path TEXT NOT NULL DEFAULT '',
                    browser_video_path TEXT NOT NULL DEFAULT '',
                    match_json_path TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    edits_json TEXT NOT NULL DEFAULT '{}',
                    pdf_path TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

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

        now = _utc_now_iso()
        mode = str(match_doc.get("court", {}).get("mode") or "doubles")
        default_title = title or f"Buổi tập {now[:10]} ({'Đôi' if mode == 'doubles' else 'Đơn'})"
        summary = compute_session_analytics(match_doc, edits={})

        with self._connect() as conn:
            existing = conn.execute("SELECT created_at, edits_json FROM sessions WHERE session_id = ?", (sid,)).fetchone()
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
                        str(video_path or ""),
                        str(browser_video_path or ""),
                        str(m_path),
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
                        str(video_path or ""),
                        str(browser_video_path or ""),
                        str(m_path),
                        json.dumps(summary, ensure_ascii=False),
                        created_at,
                        now,
                    ),
                )
            conn.commit()
        return self.get_session(sid)

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "session_id": row["session_id"],
            "title": row["title"],
            "notes": row["notes"],
            "played_at": row["played_at"],
            "mode": row["mode"],
            "status": row["status"],
            "has_video": bool(
                (row["browser_video_path"] and pathlib.Path(row["browser_video_path"]).exists())
                or (row["video_path"] and pathlib.Path(row["video_path"]).exists())
            ),
            "summary": json.loads(row["summary_json"] or "{}"),
            "edits": json.loads(row["edits_json"] or "{}"),
            "has_pdf": bool(row["pdf_path"] and pathlib.Path(row["pdf_path"]).exists()),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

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

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_raw_row(self, session_id: str) -> Optional[sqlite3.Row]:
        with self._connect() as conn:
            return conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()

    def get_session(self, session_id: str) -> Dict[str, Any]:
        row = self.get_raw_row(session_id)
        if not row:
            raise KeyError(f"Session not found: {session_id}")
        return self._row_to_dict(row)

    def get_session_match(self, session_id: str) -> Dict[str, Any]:
        row = self.get_raw_row(session_id)
        if not row:
            raise KeyError(f"Session not found: {session_id}")
        m_path = pathlib.Path(row["match_json_path"])
        if not m_path.exists():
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

        m_path = pathlib.Path(row["match_json_path"])
        raw_doc = json.loads(m_path.read_text(encoding="utf-8"))
        summary = compute_session_analytics(raw_doc, edits=edits)
        now = _utc_now_iso()

        # Invalidate cached PDF so next export reflects edits
        if row["pdf_path"]:
            pathlib.Path(row["pdf_path"]).unlink(missing_ok=True)

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, notes = ?, played_at = ?, edits_json = ?, summary_json = ?,
                    pdf_path = '', updated_at = ?
                WHERE session_id = ?
                """,
                (title, notes, played_at, json.dumps(edits, ensure_ascii=False), json.dumps(summary, ensure_ascii=False), now, session_id),
            )
            conn.commit()
        return self.get_session(session_id)

    def set_pdf_path(self, session_id: str, pdf_path: pathlib.Path) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET pdf_path = ?, updated_at = ? WHERE session_id = ?",
                (str(pdf_path), _utc_now_iso(), session_id),
            )
            conn.commit()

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
        for key in ("video_path", "browser_video_path", "match_json_path", "pdf_path"):
            raw_p = row[key]
            if not raw_p:
                continue
            p = pathlib.Path(raw_p)
            p.unlink(missing_ok=True)
            if p.parent.exists() and p.parent != self.base_dir and p.parent.name == session_id:
                try:
                    p.parent.rmdir()
                except OSError:
                    pass
        with self._connect() as conn:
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
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
