from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.storage.db import MIGRATIONS, Database
from app.storage.repositories import MilestoneRepository, NotesRepository, ProgressRepository

T0 = datetime(2026, 12, 20, 9, 0)


@pytest.fixture
def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "lab.sqlite3")
    database.migrate()
    return database


def test_newer_schema_than_the_code_is_refused(db: Database) -> None:
    with db.connect() as conn:
        conn.execute(f"PRAGMA user_version = {len(MIGRATIONS) + 1:d}")
    with pytest.raises(RuntimeError, match="newer than this code"):
        db.migrate()


def test_migrate_is_idempotent(db: Database) -> None:
    assert db.migrate() == len(MIGRATIONS)


def test_timestamps_are_stored_in_utc(db: Database) -> None:
    local = datetime(2026, 12, 20, 9, 0, tzinfo=timezone(timedelta(hours=7)))
    NotesRepository(db).put("m/l", "x", local)
    (note,) = NotesRepository(db).all()
    assert note.updated_at == local
    assert note.updated_at.utcoffset() == timedelta(0)


def test_failed_unit_of_work_rolls_back(db: Database) -> None:
    def insert_then_fail() -> None:
        with db.connect() as conn:
            conn.execute("INSERT INTO notes (ref, body, updated_at) VALUES ('m/l', 'x', 'now')")
            raise RuntimeError

    with pytest.raises(RuntimeError):
        insert_then_fail()
    assert NotesRepository(db).get("m/l") is None


class TestProgress:
    def test_passed_is_sticky(self, db: Database) -> None:
        repo = ProgressRepository(db)
        repo.record_attempt("quiz:m/l/q", "quiz", passed=False, at=T0)
        repo.record_attempt("quiz:m/l/q", "quiz", passed=True, at=T0)
        result = repo.record_attempt("quiz:m/l/q", "quiz", passed=False, at=T0)
        assert result.attempts == 3
        assert result.passed

    def test_states_only_contains_touched_refs(self, db: Database) -> None:
        repo = ProgressRepository(db)
        repo.record_attempt("read:m/l", "read", passed=True, at=T0)
        assert set(repo.states(["read:m/l", "quiz:m/l/q"])) == {"read:m/l"}
        assert repo.states([]) == {}

    def test_activity_counts_per_day(self, db: Database) -> None:
        repo = ProgressRepository(db)
        repo.record_attempt("a", "quiz", passed=False, at=T0)
        repo.record_attempt("b", "quiz", passed=False, at=T0)
        repo.record_attempt("c", "quiz", passed=False, at=datetime(2026, 12, 21, 9))
        assert repo.activity(date(2026, 12, 20)) == {date(2026, 12, 20): 2, date(2026, 12, 21): 1}
        assert repo.active_days() == {date(2026, 12, 20), date(2026, 12, 21)}

    def test_states_carry_the_last_attempt_time(self, db: Database) -> None:
        repo = ProgressRepository(db)
        later = datetime(2026, 12, 21, 9, tzinfo=UTC)
        repo.record_attempt("q", "quiz", passed=False, at=T0)
        repo.record_attempt("q", "quiz", passed=False, at=later)
        assert repo.states(["q"])["q"].last_attempt_at == later


def test_milestones_toggle(db: Database) -> None:
    repo = MilestoneRepository(db)
    repo.set_done("m", 0, done=True, at=T0)
    repo.set_done("m", 0, done=True, at=T0)
    assert repo.done_refs() == {"m#0"}
    repo.set_done("m", 0, done=False, at=T0)
    assert repo.done_refs() == frozenset()


def test_notes_upsert_and_delete(db: Database) -> None:
    repo = NotesRepository(db)
    repo.put("m/l", "first", T0)
    repo.put("m/l", "second", T0)
    assert repo.get("m/l") == "second"
    assert [n.ref for n in repo.all()] == ["m/l"]
    repo.delete("m/l")
    assert repo.get("m/l") is None
