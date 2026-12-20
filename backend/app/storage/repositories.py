"""All SQL lives here. Queries are always parameterized."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, datetime
from typing import Literal, NamedTuple

from app.domain.refs import milestone_ref
from app.storage.db import Database, utc_stamp

AttemptKind = Literal["read", "quiz", "exercise"]


class ItemProgress(NamedTuple):
    attempts: int
    passed: bool


class NoteRecord(NamedTuple):
    ref: str
    body: str
    updated_at: datetime


class ProgressRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    def record_attempt(self, ref: str, kind: AttemptKind, passed: bool, at: datetime) -> ItemProgress:
        stamp = utc_stamp(at)
        with self._db.connect() as conn:
            conn.execute(
                """
                INSERT INTO progress (ref, kind, attempts, passed, last_attempt_at, passed_at)
                VALUES (?, ?, 1, ?, ?, CASE WHEN ? THEN ? END)
                ON CONFLICT (ref) DO UPDATE SET
                    attempts = attempts + 1,
                    passed = MAX(passed, excluded.passed),
                    last_attempt_at = excluded.last_attempt_at,
                    passed_at = COALESCE(passed_at, excluded.passed_at)
                """,
                (ref, kind, int(passed), stamp, int(passed), stamp),
            )
            conn.execute(
                "INSERT INTO activity (day, count) VALUES (?, 1) ON CONFLICT (day) DO UPDATE SET count = count + 1",
                (at.date().isoformat(),),
            )
            row = conn.execute("SELECT attempts, passed FROM progress WHERE ref = ?", (ref,)).fetchone()
        return ItemProgress(row["attempts"], bool(row["passed"]))

    def states(self, refs: Iterable[str]) -> Mapping[str, ItemProgress]:
        """Progress of every given ref that has been attempted; untouched refs are absent."""
        wanted = tuple(set(refs))
        if not wanted:
            return {}
        placeholders = ",".join("?" * len(wanted))
        with self._db.connect() as conn:
            rows = conn.execute(
                f"SELECT ref, attempts, passed FROM progress WHERE ref IN ({placeholders})",  # noqa: S608 - only "?"
                wanted,
            ).fetchall()
        return {row["ref"]: ItemProgress(row["attempts"], bool(row["passed"])) for row in rows}

    def recent_refs(self, limit: int) -> tuple[str, ...]:
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT ref FROM progress ORDER BY last_attempt_at DESC, ref LIMIT ?", (limit,)
            ).fetchall()
        return tuple(row["ref"] for row in rows)

    def activity(self, since: date) -> Mapping[date, int]:
        with self._db.connect() as conn:
            rows = conn.execute("SELECT day, count FROM activity WHERE day >= ?", (since.isoformat(),)).fetchall()
        return {date.fromisoformat(row["day"]): row["count"] for row in rows}

    def active_days(self) -> frozenset[date]:
        with self._db.connect() as conn:
            rows = conn.execute("SELECT day FROM activity").fetchall()
        return frozenset(date.fromisoformat(row["day"]) for row in rows)


class MilestoneRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    def set_done(self, module: str, index: int, done: bool, at: datetime) -> None:
        ref = milestone_ref(module, index)
        with self._db.connect() as conn:
            if done:
                conn.execute("INSERT OR IGNORE INTO milestones (ref, done_at) VALUES (?, ?)", (ref, utc_stamp(at)))
            else:
                conn.execute("DELETE FROM milestones WHERE ref = ?", (ref,))

    def done_refs(self) -> frozenset[str]:
        with self._db.connect() as conn:
            rows = conn.execute("SELECT ref FROM milestones").fetchall()
        return frozenset(row["ref"] for row in rows)


class NotesRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    def all(self) -> tuple[NoteRecord, ...]:
        with self._db.connect() as conn:
            rows = conn.execute("SELECT ref, body, updated_at FROM notes ORDER BY updated_at DESC").fetchall()
        return tuple(NoteRecord(row["ref"], row["body"], datetime.fromisoformat(row["updated_at"])) for row in rows)

    def get(self, ref: str) -> str | None:
        with self._db.connect() as conn:
            row = conn.execute("SELECT body FROM notes WHERE ref = ?", (ref,)).fetchone()
        return None if row is None else str(row["body"])

    def put(self, ref: str, body: str, at: datetime) -> None:
        with self._db.connect() as conn:
            conn.execute(
                """
                INSERT INTO notes (ref, body, updated_at) VALUES (?, ?, ?)
                ON CONFLICT (ref) DO UPDATE SET body = excluded.body, updated_at = excluded.updated_at
                """,
                (ref, body, utc_stamp(at)),
            )

    def delete(self, ref: str) -> None:
        with self._db.connect() as conn:
            conn.execute("DELETE FROM notes WHERE ref = ?", (ref,))
