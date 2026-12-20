from __future__ import annotations

import shutil
import sys
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.container import Container, build_container
from app.main import create_app
from app.settings import Settings

FIXTURE_CONTENT = Path(__file__).parent / "fixtures" / "content"
LESSON = "/api/modules/sample/lessons/basics"
EXERCISE = f"{LESSON}/exercises/add"
SOLUTION = {"add.py": "def add(a, b):\n    return a + b\n"}
WRONG = {"add.py": "def add(a, b):\n    return a - b\n"}


class FakeClock:
    """A controllable clock; tests move time with `advance`."""

    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


@pytest.fixture
def content_dir(tmp_path: Path) -> Path:
    """A private copy of the sample content, so a test may edit it."""
    target = tmp_path / "content"
    shutil.copytree(FIXTURE_CONTENT, target)
    return target


@pytest.fixture
def settings(tmp_path: Path, content_dir: Path) -> Settings:
    return Settings(
        content_dir=content_dir,
        data_dir=tmp_path / "data",
        workspace_dir=tmp_path / "workspace",
        frontend_dist=tmp_path / "dist",
        run_timeout_s=30,
        python_executable=sys.executable,
    )


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(datetime(2026, 12, 20, 9, 0).astimezone())


@pytest.fixture
def container(settings: Settings, clock: FakeClock) -> Container:
    lab = build_container(settings, clock)
    lab.start()
    return lab


@pytest.fixture
def client(container: Container) -> Iterator[TestClient]:
    with TestClient(create_app(container), base_url="http://localhost:8000") as test_client:
        yield test_client
