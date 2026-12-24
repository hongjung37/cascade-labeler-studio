"""SQLite 저장소. 스레드마다 연결을 따로 쓴다."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS photos (
  id INTEGER PRIMARY KEY,
  rel_path TEXT NOT NULL UNIQUE,
  size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
  sha256 TEXT, width INTEGER, height INTEGER, format TEXT,
  captured_at TEXT, camera TEXT, lens TEXT, focal REAL, fnumber REAL, iso INTEGER, exposure TEXT,
  has_gps INTEGER NOT NULL DEFAULT 0,
  phash TEXT, dhash TEXT, fine_hash TEXT, mean_rgb TEXT, texture REAL,
  sharpness REAL, blur_level TEXT, clipped REAL,
  companions TEXT NOT NULL DEFAULT '[]',
  duplicate_of INTEGER REFERENCES photos(id) ON DELETE SET NULL,
  cluster_id INTEGER, is_rep INTEGER NOT NULL DEFAULT 1,
  status TEXT NOT NULL DEFAULT 'ok', error TEXT
);
CREATE INDEX IF NOT EXISTS idx_photos_cluster ON photos(cluster_id);
CREATE INDEX IF NOT EXISTS idx_photos_sha ON photos(sha256);
CREATE TABLE IF NOT EXISTS labels (
  photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
  stage TEXT NOT NULL, model TEXT NOT NULL, sha256 TEXT NOT NULL,
  category TEXT NOT NULL, folder TEXT NOT NULL, grade TEXT NOT NULL,
  subjects TEXT NOT NULL, confidence REAL NOT NULL, reason TEXT NOT NULL, warnings TEXT NOT NULL,
  input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL NOT NULL, is_mock INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (photo_id, stage)
);
CREATE TABLE IF NOT EXISTS failures (
  photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
  stage TEXT NOT NULL, attempts INTEGER NOT NULL, error TEXT NOT NULL,
  PRIMARY KEY (photo_id, stage)
);
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY, stage TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
  status TEXT NOT NULL, input_path TEXT NOT NULL, output_path TEXT, remote_id TEXT,
  requests INTEGER NOT NULL, est_cost REAL NOT NULL, is_mock INTEGER NOT NULL,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, error TEXT
);
CREATE TABLE IF NOT EXISTS job_items (
  job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
  custom_id TEXT NOT NULL, photo_id INTEGER NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
  PRIMARY KEY (job_id, custom_id)
);
CREATE INDEX IF NOT EXISTS idx_job_items_photo ON job_items(photo_id);
CREATE TABLE IF NOT EXISTS spend (
  id INTEGER PRIMARY KEY, stage TEXT NOT NULL, model TEXT NOT NULL,
  input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
  cost_usd REAL NOT NULL, is_mock INTEGER NOT NULL, ok INTEGER NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
  photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
  category TEXT NOT NULL, folder TEXT NOT NULL, grade TEXT NOT NULL, subjects TEXT NOT NULL,
  confidence REAL NOT NULL, source TEXT NOT NULL, needs_review INTEGER NOT NULL,
  is_audit INTEGER NOT NULL DEFAULT 0, reasons TEXT NOT NULL, priority REAL NOT NULL,
  is_mock INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decisions_queue ON decisions(needs_review, priority DESC);
CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY, photo_id INTEGER NOT NULL, action TEXT NOT NULL, mode TEXT NOT NULL,
  before_json TEXT NOT NULL, after_json TEXT NOT NULL,
  model_agreed INTEGER NOT NULL, was_audit INTEGER NOT NULL,
  created_at TEXT NOT NULL, undone_at TEXT
);
CREATE TABLE IF NOT EXISTS gold (
  photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
  category TEXT, folder TEXT, grade TEXT, source TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def loads(text: str | None, default: Any) -> Any:
    if not text:
        return default
    return json.loads(text)


class Store:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._all: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        with self.tx() as db:
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    db.execute(statement)
            db.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))

    @property
    def db(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
            except sqlite3.OperationalError:
                pass  # 네트워크 드라이브 등 WAL을 지원하지 않는 위치
            conn.execute("PRAGMA foreign_keys = ON")
            self._local.conn = conn
            with self._lock:
                self._all.append(conn)
        return conn

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """중첩하면 바깥 트랜잭션에 합류한다."""
        conn = self.db
        if conn.in_transaction:
            yield conn
            return
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            for conn in self._all:
                conn.close()
            self._all.clear()
        self._local = threading.local()

    def release(self) -> None:
        """이 스레드의 연결만 닫는다. 요청마다 스레드를 새로 만드는 웹 서버에서 쓴다."""
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            self._local.conn = None
            with self._lock:
                if conn in self._all:
                    self._all.remove(conn)
            conn.close()

    def rows(self, sql: str, args: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return self.db.execute(sql, tuple(args)).fetchall()

    def one(self, sql: str, args: Iterable[Any] = ()) -> sqlite3.Row | None:
        return self.db.execute(sql, tuple(args)).fetchone()

    def scalar(self, sql: str, args: Iterable[Any] = ()) -> Any:
        row = self.one(sql, args)
        return row[0] if row else None

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        value = self.scalar("SELECT value FROM meta WHERE key = ?", (key,))
        return default if value is None else str(value)

    def set_meta(self, key: str, value: str) -> None:
        with self.tx() as db:
            db.execute(
                "INSERT INTO meta VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value)
            )
