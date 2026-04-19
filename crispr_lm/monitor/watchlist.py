"""Watchlist: SQLite-backed registry of defects the monitor polls.

Each entry is a defect (prompt + expected + wrong) the user wants the
daemon checked against periodically. Entries persist across server
restarts in ``pipeline_runs/index.sqlite``. The table is deliberately
flat — no relationships — so the whole watchlist is a scan, which is
fine for the O(tens) of entries a single user maintains.

Concurrency model: all reads and writes go through short-lived
``sqlite3.connect`` calls. SQLite's default journal mode handles the
low write rate; a single bg thread sweeping every N seconds plus an
occasional GUI add/remove is well within capacity.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DB_PATH = Path("pipeline_runs/index.sqlite")

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS watchlist (
    id               TEXT PRIMARY KEY,
    prompt           TEXT NOT NULL,
    expected         TEXT NOT NULL,
    wrong            TEXT NOT NULL,
    category         TEXT NOT NULL DEFAULT '',
    enabled          INTEGER NOT NULL DEFAULT 1,
    added_at         REAL NOT NULL,
    last_checked_at  REAL,
    last_status      TEXT NOT NULL DEFAULT 'unknown',
    consecutive_failures INTEGER NOT NULL DEFAULT 0
);
"""


@dataclass
class WatchlistEntry:
    """One defect the monitor probes.

    ``last_status`` is one of: ``"unknown"`` (never checked), ``"fixed"``
    (expected seen in answer), ``"wrong"`` (wrong seen), ``"mixed"``
    (both), or ``"neither"``. The MonitorTriggered event fires when a
    run transitions from a good state (fixed) to a bad one (wrong /
    mixed / neither) for ``consecutive_failures`` sweeps in a row
    (default 3, anti-flap).
    """

    id: str
    prompt: str
    expected: str
    wrong: str
    category: str = ""
    enabled: bool = True
    added_at: float = field(default_factory=time.time)
    last_checked_at: float | None = None
    last_status: str = "unknown"
    consecutive_failures: int = 0

    @staticmethod
    def compute_id(prompt: str, expected: str, wrong: str) -> str:
        """Deterministic 12-char id from the defect triple.

        Adding the same defect twice is a no-op rather than creating a
        duplicate row — the primary-key collision is the dedup guard.
        """
        h = hashlib.sha256()
        h.update(prompt.strip().encode())
        h.update(b"\x00")
        h.update(expected.strip().encode())
        h.update(b"\x00")
        h.update(wrong.strip().encode())
        return h.hexdigest()[:12]

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "expected": self.expected,
            "wrong": self.wrong,
            "category": self.category,
            "enabled": self.enabled,
            "added_at": self.added_at,
            "last_checked_at": self.last_checked_at,
            "last_status": self.last_status,
            "consecutive_failures": self.consecutive_failures,
        }


class Watchlist:
    """SQLite-backed watchlist.

    Thread-safe for concurrent reads and single-writer patterns (the
    monitor's sweep updates, the GUI's add/remove). SQLite's connection
    is re-created per operation to avoid cross-thread reuse issues.
    """

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(_CREATE_TABLE_SQL)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5.0)

    # ── CRUD ──────────────────────────────────────────────────────────

    def add(
        self,
        prompt: str,
        expected: str,
        wrong: str,
        category: str = "",
    ) -> WatchlistEntry:
        """Insert or upsert an entry. Idempotent on (prompt, expected, wrong)."""
        entry = WatchlistEntry(
            id=WatchlistEntry.compute_id(prompt, expected, wrong),
            prompt=prompt.strip(),
            expected=expected.strip(),
            wrong=wrong.strip(),
            category=category,
        )
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO watchlist
                (id, prompt, expected, wrong, category, enabled, added_at,
                 last_checked_at, last_status, consecutive_failures)
                VALUES (?, ?, ?, ?, ?, 1, ?, NULL, 'unknown', 0)
                """,
                (
                    entry.id,
                    entry.prompt,
                    entry.expected,
                    entry.wrong,
                    entry.category,
                    entry.added_at,
                ),
            )
        return self.get(entry.id) or entry

    def remove(self, entry_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM watchlist WHERE id = ?", (entry_id,))
            return cur.rowcount > 0

    def set_enabled(self, entry_id: str, enabled: bool) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE watchlist SET enabled = ? WHERE id = ?",
                (1 if enabled else 0, entry_id),
            )
            return cur.rowcount > 0

    def get(self, entry_id: str) -> WatchlistEntry | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM watchlist WHERE id = ?", (entry_id,)
            ).fetchone()
        if row is None:
            return None
        return _row_to_entry(_cols(), row)

    def list_all(self, enabled_only: bool = False) -> list[WatchlistEntry]:
        sql = "SELECT * FROM watchlist"
        if enabled_only:
            sql += " WHERE enabled = 1"
        sql += " ORDER BY added_at DESC"
        with self._conn() as conn:
            rows = conn.execute(sql).fetchall()
        cols = _cols()
        return [_row_to_entry(cols, r) for r in rows]

    def record_check(
        self, entry_id: str, status: str, consecutive_failures: int
    ) -> None:
        """Update last_status + timestamp + consecutive_failures after a sweep."""
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE watchlist
                SET last_checked_at = ?,
                    last_status = ?,
                    consecutive_failures = ?
                WHERE id = ?
                """,
                (time.time(), status, consecutive_failures, entry_id),
            )


# ── helpers ─────────────────────────────────────────────────────────────


def _cols() -> list[str]:
    return [
        "id", "prompt", "expected", "wrong", "category", "enabled",
        "added_at", "last_checked_at", "last_status", "consecutive_failures",
    ]


def _row_to_entry(cols: list[str], row: tuple) -> WatchlistEntry:
    d = dict(zip(cols, row, strict=False))
    return WatchlistEntry(
        id=str(d["id"]),
        prompt=str(d["prompt"]),
        expected=str(d["expected"]),
        wrong=str(d["wrong"]),
        category=str(d["category"]),
        enabled=bool(d["enabled"]),
        added_at=float(d["added_at"]),
        last_checked_at=(
            float(d["last_checked_at"]) if d["last_checked_at"] is not None else None
        ),
        last_status=str(d["last_status"]),
        consecutive_failures=int(d["consecutive_failures"]),
    )
