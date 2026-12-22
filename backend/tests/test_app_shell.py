"""Composition-level behaviour: settings, the /api/system probe, and serving the built frontend."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.container import build_container
from app.main import create_app
from app.settings import DEFAULT_RUN_TIMEOUT_S, Settings
from tests.conftest import FakeClock


class TestSettings:
    def test_defaults_point_inside_the_repo(self) -> None:
        settings = Settings.from_env({})
        assert settings.content_dir.name == "content"
        assert settings.run_timeout_s == DEFAULT_RUN_TIMEOUT_S
        assert settings.runs_dir == settings.workspace_dir / ".runs"

    def test_env_overrides(self, tmp_path: Path) -> None:
        settings = Settings.from_env({"LAB_CONTENT_DIR": str(tmp_path), "LAB_RUN_TIMEOUT_S": "5"})
        assert (settings.content_dir, settings.run_timeout_s) == (tmp_path.resolve(), 5.0)

    @pytest.mark.parametrize("raw", ["abc", "0", "-1"])
    def test_invalid_timeout_fails_fast(self, raw: str) -> None:
        with pytest.raises(ValueError, match="LAB_RUN_TIMEOUT_S"):
            Settings.from_env({"LAB_RUN_TIMEOUT_S": raw})


def test_system_reports_the_machine(client: TestClient) -> None:
    body = client.get("/api/system").json()
    assert body["python"].count(".") == 2
    assert body["cpu_count"] >= 1
    assert {"cpu_limit", "memory_limit_mb"} <= set(body)  # None outside a cgroup v2 container
    assert set(body["tools"]) == {"g++", "nvcc", "cmake"}
    assert client.get("/api/system").json() == body  # served from the 15 s cache


class TestFrontend:
    @pytest.fixture
    def spa(self, settings: Settings, clock: FakeClock) -> TestClient:
        dist = settings.frontend_dist
        (dist / "assets").mkdir(parents=True)
        (dist / "index.html").write_text("<html>app</html>")
        (dist / "assets" / "app.js").write_text("console.log(1)")
        return TestClient(create_app(build_container(settings, clock)), base_url="http://localhost")

    def test_files_and_client_side_routes(self, spa: TestClient) -> None:
        assert spa.get("/assets/app.js").text == "console.log(1)"
        assert spa.get("/").text == "<html>app</html>"
        assert spa.get("/modules/sample/lessons/basics").text == "<html>app</html>"

    def test_cannot_escape_dist(self, spa: TestClient) -> None:
        assert spa.get("/..%2f..%2fetc/passwd").text == "<html>app</html>"

    def test_api_paths_never_fall_back_to_index(self, spa: TestClient) -> None:
        response = spa.get("/api/nope")
        assert response.status_code == 404
        assert response.headers["content-type"].startswith("application/json")

    def test_unbuilt_frontend_explains_itself(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 404
        assert "npm run build" in response.json()["detail"]
