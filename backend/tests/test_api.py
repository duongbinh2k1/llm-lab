"""End-to-end through HTTP: routing, status codes, the error contract and the localhost guard."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from app.api.security import LocalhostOnlyMiddleware
from app.container import build_container
from app.main import create_app
from app.settings import Settings
from tests.conftest import EXERCISE, LESSON, SOLUTION, WRONG, FakeClock


class TestReading:
    def test_roadmap(self, client: TestClient) -> None:
        body = client.get("/api/roadmap").json()
        assert [s["status"] for s in body["phases"][0]["sections"]] == ["not_started", "outline"]

    def test_lesson_hides_answers_and_tests(self, client: TestClient) -> None:
        body = client.get(LESSON).json()
        assert body["read"] is False
        text = str(body)
        assert "test_add" not in text
        assert "return a + b" not in text
        single = next(q for q in body["questions"] if q["type"] == "single")
        assert "answer" not in single["data"]
        assert body["exercises"][0]["files"]["add.py"].startswith("def add")

    def test_dashboard_and_module(self, client: TestClient) -> None:
        assert client.get("/api/dashboard").status_code == 200
        assert len(client.get("/api/modules/sample").json()["milestones"]) == 2

    def test_health(self, client: TestClient) -> None:
        body = client.get("/api/health").json()
        assert body["status"] == "ok"
        assert "numeric" in body["question_types"]
        assert "python" in body["runners"]


class TestPractice:
    def test_answer_reveals_after_answering(self, client: TestClient) -> None:
        body = client.post(f"{LESSON}/questions/pick-one/answer", json={"answer": 2}).json()
        assert body == {"correct": False, "explanation": "The first is first.", "reveal": 0, "attempts": 1}

    def test_check_records_progress(self, client: TestClient) -> None:
        failed = client.post(f"{EXERCISE}/check", json={"files": WRONG}).json()
        assert failed["passed"] is False
        assert failed["attempts"] == 1
        passed = client.post(f"{EXERCISE}/check", json={"files": SOLUTION}).json()
        assert passed["passed"] is True
        assert len(passed["report"]["tests"]) == 2
        assert client.get(LESSON).json()["exercises"][0]["state"] == {"attempts": 2, "passed": True}

    def test_run_does_not_record_progress(self, client: TestClient) -> None:
        result = client.post(f"{EXERCISE}/run", json={"files": {}}).json()
        assert result["stdout"] == "0\n"
        assert client.get(LESSON).json()["exercises"][0]["state"]["attempts"] == 0

    def test_hints_and_solution(self, client: TestClient) -> None:
        assert client.get(f"{EXERCISE}/hints/0").json() == {"hint": "Use the + operator."}
        assert client.get(f"{EXERCISE}/hints/9").status_code == 404
        assert "a + b" in client.get(f"{EXERCISE}/solution").json()["files"]["add.py"]

    def test_scratch(self, client: TestClient) -> None:
        assert (
            client.post("/api/scratch/run", json={"language": "python", "code": "print(1)"}).json()["stdout"] == "1\n"
        )
        assert client.post("/api/scratch/run", json={"language": "cobol", "code": ""}).status_code == 422

    def test_mark_read_and_milestones(self, client: TestClient) -> None:
        assert client.post(f"{LESSON}/read").status_code == 204
        assert client.get(LESSON).json()["read"] is True
        assert client.put("/api/modules/sample/milestones/0", json={"done": True}).status_code == 204
        assert client.put("/api/modules/sample/milestones/5", json={"done": True}).status_code == 404


class TestNotes:
    def test_save_read_list_and_delete(self, client: TestClient) -> None:
        assert client.put("/api/notes/sample/basics", json={"body": "remember"}).status_code == 204
        assert client.get("/api/notes/sample/basics").json() == {"body": "remember"}
        assert [n["ref"] for n in client.get("/api/notes").json()["notes"]] == ["sample/basics"]
        client.put("/api/notes/sample/basics", json={"body": "   "})
        assert client.get("/api/notes").json() == {"notes": []}

    def test_note_for_unknown_lesson(self, client: TestClient) -> None:
        assert client.put("/api/notes/sample/nope", json={"body": "x"}).status_code == 404


class TestErrors:
    @pytest.mark.parametrize(
        ("method", "path", "body", "status"),
        [
            ("get", "/api/modules/nope", None, 404),
            ("get", "/api/modules/Bad..Id", None, 422),
            ("post", f"{LESSON}/questions/nope/answer", {"answer": 1}, 404),
            ("post", f"{LESSON}/questions/pick-one/answer", {"answer": "zero"}, 422),
            ("post", f"{EXERCISE}/check", {"files": {"tests/test_add.py": "def test_x(): pass"}}, 422),
            ("post", f"{EXERCISE}/check", {"files": {"../escape.py": ""}}, 422),
            ("get", "/api/does-not-exist", None, 404),
        ],
    )
    def test_status_codes(self, client: TestClient, method: str, path: str, body: object, status: int) -> None:
        response = client.request(method.upper(), path, json=body)
        assert response.status_code == status
        assert response.headers["content-type"].startswith("application/json")
        assert "detail" in response.json()

    def test_broken_content_is_a_server_error_with_detail(self, client: TestClient, content_dir: Path) -> None:
        (content_dir / "modules/sample/module.yaml").write_text("id: [")
        response = client.get("/api/modules/sample")
        assert response.status_code == 500
        assert "invalid YAML" in response.json()["detail"]

    def test_roadmap_pointing_at_missing_module_names_it(self, client: TestClient, content_dir: Path) -> None:
        roadmap = content_dir / "roadmap.yaml"
        roadmap.write_text(roadmap.read_text().replace("tag: OPTIONAL", "tag: OPTIONAL\n        module: ghost"))
        response = client.get("/api/dashboard")
        assert response.status_code == 500
        assert "missing module 'ghost'" in response.json()["detail"]

    def test_orphan_exercise_folder_is_not_reachable(self, client: TestClient, content_dir: Path) -> None:
        orphan = content_dir / "modules/sample/lessons/basics/exercises/orphan"
        shutil.copytree(orphan.parent / "add", orphan)
        (orphan / "exercise.yaml").write_text((orphan / "exercise.yaml").read_text().replace("id: add", "id: orphan"))
        assert client.get(f"{LESSON}/exercises/orphan/solution").status_code == 404
        assert client.get(f"{LESSON}/exercises/orphan/hints/0").status_code == 404


class TestLocalhostGuard:
    @pytest.mark.parametrize("host", ["localhost:8000", "127.0.0.1:8000", "[::1]:8000"])
    def test_local_hosts_allowed(self, client: TestClient, host: str) -> None:
        assert client.get("/api/health", headers={"host": host}).status_code == 200

    def test_foreign_host_is_forbidden(self, client: TestClient) -> None:
        assert client.get("/api/health", headers={"host": "evil.example:8000"}).status_code == 403

    def test_foreign_origin_is_forbidden(self, client: TestClient) -> None:
        response = client.post(f"{LESSON}/read", headers={"origin": "https://evil.example"})
        assert response.status_code == 403

    def test_same_origin_is_allowed(self, client: TestClient) -> None:
        assert client.post(f"{LESSON}/read", headers={"origin": "http://localhost:8000"}).status_code == 204

    def test_other_local_port_is_forbidden(self, client: TestClient) -> None:
        """Another local app or dev server must not be able to run code here."""
        assert client.post("/api/scratch/run", headers={"origin": "http://localhost:3000"}).status_code == 403

    def test_configured_dev_origin_is_allowed(self, settings: Settings, clock: FakeClock) -> None:
        dev = replace(settings, allowed_origins=("http://localhost:5173",))
        with TestClient(create_app(build_container(dev, clock)), base_url="http://localhost:8000") as client:
            assert client.post(f"{LESSON}/read", headers={"origin": "http://localhost:5173"}).status_code == 204

    def test_websocket_with_foreign_origin_is_closed(self) -> None:
        async def echo(websocket: WebSocket) -> None:
            await websocket.accept()
            await websocket.send_text("hello")
            await websocket.close()

        app = Starlette(routes=[WebSocketRoute("/ws", echo)])
        app.add_middleware(LocalhostOnlyMiddleware)
        client = TestClient(app, base_url="http://localhost")
        with client.websocket_connect("ws://localhost/ws", headers={"origin": "http://localhost"}) as ws:
            assert ws.receive_text() == "hello"
        with (
            pytest.raises(WebSocketDisconnect) as closed,
            client.websocket_connect("ws://localhost/ws", headers={"origin": "https://evil.example"}),
        ):
            pass
        assert closed.value.code == 1008


class TestBoundaryValidation:
    # JSON may carry a lone surrogate as an escape; it cannot even be encoded client-side, so send raw text.
    LONE_SURROGATE = "\\ud800"

    def _send(self, client: TestClient, method: str, path: str, raw_json: str) -> int:
        headers = {"content-type": "application/json"}
        return client.request(method, path, content=raw_json, headers=headers).status_code

    def test_lone_surrogate_in_files_is_rejected(self, client: TestClient) -> None:
        body = f'{{"files": {{"add.py": "{self.LONE_SURROGATE}"}}}}'
        assert self._send(client, "POST", f"{EXERCISE}/run", body) == 422

    def test_lone_surrogate_in_scratch_and_notes_is_rejected(self, client: TestClient) -> None:
        scratch = f'{{"language": "python", "code": "{self.LONE_SURROGATE}"}}'
        assert self._send(client, "POST", "/api/scratch/run", scratch) == 422
        note = f'{{"body": "{self.LONE_SURROGATE}"}}'
        assert self._send(client, "PUT", "/api/notes/sample/basics", note) == 422

    def test_oversized_bodies_are_rejected(self, client: TestClient) -> None:
        assert client.put("/api/notes/sample/basics", json={"body": "x" * 100_001}).status_code == 422
        too_many = {f"f{i}.py": "" for i in range(33)}
        assert client.post(f"{EXERCISE}/run", json={"files": too_many}).status_code == 422

    def test_userinfo_host_is_forbidden(self, client: TestClient) -> None:
        assert client.get("/api/health", headers={"host": "evil.example@localhost"}).status_code == 403
