from __future__ import annotations
import contextlib
import os
import pathlib
import sqlite3
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


def translate_sql(sql: str, is_postgres: bool) -> str:
    """Translate SQLite `?` positional placeholders to PostgreSQL `%s`."""
    if not is_postgres:
        return sql
    out: List[str] = []
    in_single = False
    for ch in sql:
        if ch == "'":
            in_single = not in_single
            out.append(ch)
        elif ch == "?" and not in_single:
            out.append("%s")
        else:
            out.append(ch)
    return "".join(out)


class DbConnection:
    """Thin adapter normalizing SQLite and PostgreSQL dict rows."""

    def __init__(self, conn: Any, is_postgres: bool) -> None:
        self._conn = conn
        self.is_postgres = is_postgres

    def execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        q = translate_sql(sql, self.is_postgres)
        if self.is_postgres:
            cur = self._conn.cursor()
            cur.execute(q, params)
            return cur
        return self._conn.execute(q, params)

    def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
        cur = self.execute(sql, params)
        row = cur.fetchone()
        if row is None:
            return None
        return dict(row)

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        cur = self.execute(sql, params)
        rows = cur.fetchall()
        return [dict(r) for r in rows]

    def commit(self) -> None:
        self._conn.commit()


_JOBS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    progress_pct INTEGER NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    video_path TEXT NOT NULL DEFAULT '',
    browser_video_path TEXT NOT NULL DEFAULT '',
    calib_json TEXT NOT NULL DEFAULT '{}',
    match_json_path TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    draft_id TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    rq_job_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT ''
)
"""

_JOBS_MIGRATION_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("message", "TEXT NOT NULL DEFAULT ''"),
    ("session_id", "TEXT NOT NULL DEFAULT ''"),
    ("draft_id", "TEXT NOT NULL DEFAULT ''"),
    ("title", "TEXT NOT NULL DEFAULT ''"),
    ("rq_job_id", "TEXT NOT NULL DEFAULT ''"),
    ("created_at", "TEXT NOT NULL DEFAULT ''"),
    ("updated_at", "TEXT NOT NULL DEFAULT ''"),
)

_SESSIONS_SCHEMA_SQL = """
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


class DatabaseBackend:
    """Dual-mode database layer: PostgreSQL via DATABASE_URL, SQLite fallback locally."""

    def __init__(
        self,
        sqlite_path: Optional[pathlib.Path] = None,
        database_url: Optional[str] = None,
    ) -> None:
        raw_url = database_url if database_url is not None else os.environ.get("DATABASE_URL", "")
        self.database_url = raw_url.strip()
        self.is_postgres = self.database_url.startswith(("postgres://", "postgresql://"))
        self.sqlite_path = sqlite_path
        if not self.is_postgres:
            if self.sqlite_path is None:
                raise ValueError("sqlite_path is required when DATABASE_URL is not configured")
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @property
    def backend_name(self) -> str:
        return "postgres" if self.is_postgres else "sqlite"

    @contextlib.contextmanager
    def connect(self) -> Iterator[DbConnection]:
        if self.is_postgres:
            import psycopg
            from psycopg.rows import dict_row

            conn = psycopg.connect(self.database_url, row_factory=dict_row)
            try:
                yield DbConnection(conn, is_postgres=True)
            finally:
                conn.close()
        else:
            assert self.sqlite_path is not None
            conn = sqlite3.connect(str(self.sqlite_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            try:
                yield DbConnection(conn, is_postgres=False)
            finally:
                conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.execute(_JOBS_SCHEMA_SQL)
            conn.execute(_SESSIONS_SCHEMA_SQL)
            if not self.is_postgres:
                rows = conn.fetchall("PRAGMA table_info(jobs)")
                existing_cols = {str(r["name"]) for r in rows}
                for col_name, col_ddl in _JOBS_MIGRATION_COLUMNS:
                    if col_name not in existing_cols:
                        conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_ddl}")
            else:
                for col_name, col_ddl in _JOBS_MIGRATION_COLUMNS:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN IF NOT EXISTS {col_name} {col_ddl}")
            conn.commit()

    def ping(self) -> Tuple[bool, str]:
        try:
            with self.connect() as conn:
                conn.fetchone("SELECT 1 AS ok")
            return True, self.backend_name
        except Exception as exc:
            return False, str(exc)
