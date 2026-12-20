"""SQLite connection handling and schema migrations.

Migrations are append-only: never edit a migration that has shipped, add a new one at the end.
`PRAGMA user_version` records how many have been applied.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

# Each migration is a tuple of statements, run in order inside one transaction.
MIGRATIONS: Final[tuple[tuple[str, ...], ...]] = (
    (
        # Progress per ref. `passed` is sticky: once passed, a later wrong attempt never clears it.
        """
        CREATE TABLE progress (
            ref TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            passed INTEGER NOT NULL DEFAULT 0,
            last_attempt_at TEXT NOT NULL,
            passed_at TEXT
        )
        """,
        "CREATE INDEX progress_last_attempt ON progress (last_attempt_at)",
        # Activity per *local* calendar day, which is what a streak means to the learner.
        "CREATE TABLE activity (day TEXT PRIMARY KEY, count INTEGER NOT NULL)",
        "CREATE TABLE milestones (ref TEXT PRIMARY KEY, done_at TEXT NOT NULL)",
        "CREATE TABLE notes (ref TEXT PRIMARY KEY, body TEXT NOT NULL, updated_at TEXT NOT NULL)",
    ),
)

_BUSY_TIMEOUT_S: Final = 5.0
TransactionMode = Literal["DEFERRED", "IMMEDIATE"]


def utc_stamp(at: datetime) -> str:
    """Timestamps are stored in UTC so they sort correctly across DST and timezone changes."""
    return at.astimezone(UTC).isoformat()


class Database:
    def __init__(self, path: Path) -> None:
        self._path = path

    @contextmanager
    def connect(self, mode: TransactionMode = "DEFERRED") -> Iterator[sqlite3.Connection]:
        """One short-lived connection per unit of work, committed on success, rolled back on error.

        Transactions are explicit because the sqlite3 module's implicit ones leave DDL in autocommit,
        which would make a half-applied migration possible.
        """
        with closing(sqlite3.connect(self._path, timeout=_BUSY_TIMEOUT_S, isolation_level=None)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(f"BEGIN {mode}")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def migrate(self) -> int:
        """Apply pending migrations; returns the resulting schema version."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path, timeout=_BUSY_TIMEOUT_S, isolation_level=None)) as conn:
            # WAL lets readers proceed while a request writes; it is persistent, so setting it once suffices.
            conn.execute("PRAGMA journal_mode = WAL")
        # IMMEDIATE takes the write lock up front, so two processes cannot both apply the same migration.
        with self.connect("IMMEDIATE") as conn:
            version: int = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > len(MIGRATIONS):
                raise RuntimeError(
                    f"database schema v{version} is newer than this code (v{len(MIGRATIONS)}); update the lab"
                )
            for number, statements in enumerate(MIGRATIONS[version:], start=version + 1):
                for statement in statements:
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {number:d}")
            return len(MIGRATIONS)
