"""The machine panel's data: container caps from cgroup v2 and GPU load from nvidia-smi (docs/04, "Hệ thống")."""

from __future__ import annotations

import os
import stat
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.execution.cgroup import CgroupLimits, parse_cpu_max, parse_memory_max, read_limits
from app.execution.system_probe import SystemProbe
from app.services.system import _TtlCache

GIB = 1024**3


def _cgroup(root: Path, path: str, **files: str) -> None:
    directory = root.joinpath(*path.strip("/").split("/")) if path.strip("/") else root
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (directory / name.replace("_", ".")).write_text(text)


def _self_cgroup(tmp_path: Path, line: str) -> Path:
    path = tmp_path / "self-cgroup"
    path.write_text(line)
    return path


class TestParse:
    @pytest.mark.parametrize(
        ("text", "cpus"),
        [("800000 100000\n", 8.0), ("150000 100000", 1.5), ("max 100000\n", None), ("", None), (None, None)],
    )
    def test_cpu_max(self, text: str | None, cpus: float | None) -> None:
        assert parse_cpu_max(text) == cpus

    @pytest.mark.parametrize("text", ["abc 100000", "800000 0", "1 2 3"])
    def test_malformed_cpu_max_is_unknown(self, text: str) -> None:
        assert parse_cpu_max(text) is None

    @pytest.mark.parametrize(("text", "limit"), [("25067257856\n", 25067257856), ("max\n", None), ("-1", None)])
    def test_memory_max(self, text: str, limit: int | None) -> None:
        assert parse_memory_max(text) == limit


class TestReadLimits:
    def test_container_with_its_own_namespace(self, tmp_path: Path) -> None:
        root = tmp_path / "cg"
        _cgroup(root, "/", cpu_max="800000 100000\n", memory_max=f"{24 * GIB}\n")
        assert read_limits(root, _self_cgroup(tmp_path, "0::/\n")) == CgroupLimits(cpus=8.0, memory_bytes=24 * GIB)

    def test_tightest_cap_on_the_path_to_the_root_wins(self, tmp_path: Path) -> None:
        root = tmp_path / "cg"
        _cgroup(root, "/", cpu_max="max 100000")
        _cgroup(root, "/user.slice", cpu_max="200000 100000", memory_max=f"{8 * GIB}")
        _cgroup(root, "/user.slice/lab.scope", cpu_max="400000 100000", memory_max="max")
        limits = read_limits(root, _self_cgroup(tmp_path, "1:name=systemd:/x\n0::/user.slice/lab.scope\n"))
        assert limits == CgroupLimits(cpus=2.0, memory_bytes=8 * GIB)

    def test_no_cgroup_v2_means_unknown(self, tmp_path: Path) -> None:
        unknown = CgroupLimits(cpus=None, memory_bytes=None)
        assert read_limits(tmp_path / "cg", tmp_path / "missing") == unknown
        assert read_limits(tmp_path / "cg", _self_cgroup(tmp_path, "4:memory:/docker/abc\n")) == unknown

    def test_dot_dot_in_the_path_cannot_leave_the_root(self, tmp_path: Path) -> None:
        _cgroup(tmp_path, "/", cpu_max="100000 100000")  # outside the cgroup root
        root = tmp_path / "cg"
        _cgroup(root, "/", cpu_max="300000 100000")
        assert read_limits(root, _self_cgroup(tmp_path, "0::/../..\n")).cpus == 3.0


class FakeNvidiaSmi:
    """An `nvidia-smi` on PATH: stats rows for `--query-gpu=index,...`, the info row otherwise. Each call is
    appended to `calls`; `fail()` makes it exit 1."""

    STATS = (
        "0, 37, 3210, 16311, 54, 45.20, 180.00, NVIDIA GeForce RTX 5060 Ti\n"
        "1, [N/A], 0, 15360, [Not Supported], [N/A], 70.00, Tesla T4, rev, B\n"
        "[N/A], 1, 2\n"
    )
    INFO = "16311, 616.92, NVIDIA GeForce RTX 5060 Ti\n"

    def __init__(self, directory: Path) -> None:
        self.calls = directory / "calls"
        self._failing = directory / "failing"
        script = directory / "nvidia-smi"
        script.write_text(
            f"#!{sys.executable}\n"
            "import pathlib, sys\n"
            f"pathlib.Path({str(self.calls)!r}).open('a').write('call\\n')\n"
            f"if pathlib.Path({str(self._failing)!r}).exists(): sys.exit(1)\n"
            "query = next(a for a in sys.argv if a.startswith('--query-gpu='))\n"
            f"print({self.STATS!r} if query.startswith('--query-gpu=index,') else {self.INFO!r}, end='')\n"
        )
        script.chmod(script.stat().st_mode | stat.S_IXUSR)

    def fail(self) -> None:
        self._failing.touch()

    def call_count(self) -> int:
        return len(self.calls.read_text().splitlines()) if self.calls.exists() else 0


@pytest.fixture
def fake_nvidia_smi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeNvidiaSmi:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return FakeNvidiaSmi(bin_dir)


class TestProbe:
    def test_snapshot_reports_machine_and_container_caps(self, tmp_path: Path, fake_nvidia_smi: FakeNvidiaSmi) -> None:
        root = tmp_path / "cg"
        _cgroup(root, "/", cpu_max="800000 100000", memory_max=f"{24 * GIB}")
        probe = SystemProbe(sys.executable, tmp_path, root, _self_cgroup(tmp_path, "0::/\n"))
        view = probe.snapshot()
        assert (view.cpu_limit, view.memory_limit_mb) == (8.0, 24 * 1024)
        assert view.cpu_count == os.cpu_count()
        assert [(gpu.name, gpu.memory_total_mb, gpu.driver_version) for gpu in view.gpus] == [
            ("NVIDIA GeForce RTX 5060 Ti", 16311, "616.92")
        ]

    def test_gpu_stats(self, tmp_path: Path, fake_nvidia_smi: FakeNvidiaSmi) -> None:
        first, second = SystemProbe(sys.executable, tmp_path).gpu_stats()  # the "[N/A], 1, 2" row is dropped
        assert (first.index, first.name, first.utilization_percent, first.memory_used_mb) == (
            0,
            "NVIDIA GeForce RTX 5060 Ti",
            37,
            3210,
        )
        assert (first.memory_total_mb, first.temperature_c, first.power_w, first.power_limit_w) == (
            16311,
            54,
            45.2,
            180.0,
        )
        # Unreported fields are unknown, and a comma in the name does not shift the other fields.
        assert (second.index, second.name, second.memory_used_mb, second.power_limit_w) == (
            1,
            "Tesla T4, rev, B",
            0,
            70.0,
        )
        assert (second.utilization_percent, second.temperature_c, second.power_w) == (None, None, None)

    def test_failing_nvidia_smi_means_no_gpus(
        self, tmp_path: Path, fake_nvidia_smi: FakeNvidiaSmi, caplog: pytest.LogCaptureFixture
    ) -> None:
        fake_nvidia_smi.fail()
        assert SystemProbe(sys.executable, tmp_path).gpu_stats() == ()
        assert "nvidia-smi failed" in caplog.text

    def test_no_nvidia_smi_means_no_gpus(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PATH", str(tmp_path))
        assert SystemProbe(sys.executable, tmp_path).gpu_stats() == ()


def test_gpu_endpoint_is_cached(client: TestClient, fake_nvidia_smi: FakeNvidiaSmi) -> None:
    body = client.get("/api/system/gpu").json()
    assert [gpu["utilization_percent"] for gpu in body["gpus"]] == [37, None]
    assert client.get("/api/system/gpu").json() == body
    assert fake_nvidia_smi.call_count() == 1


class TestTtlCache:
    def test_reloads_only_after_the_ttl(self, monkeypatch: pytest.MonkeyPatch) -> None:
        now = [100.0]
        monkeypatch.setattr(time, "monotonic", lambda: now[0])
        loads = iter(range(10))
        cache = _TtlCache(lambda: next(loads), ttl_s=1.0)
        assert (cache.get(), cache.get()) == (0, 0)
        now[0] += 1.5
        assert cache.get() == 1

    def test_a_slow_load_is_stamped_when_it_ends(self, monkeypatch: pytest.MonkeyPatch) -> None:
        now = [100.0]
        monkeypatch.setattr(time, "monotonic", lambda: now[0])

        def slow() -> str:
            now[0] += 5.0  # longer than the TTL
            return "value"

        cache = _TtlCache(slow, ttl_s=1.0)
        assert cache.get() == "value"
        assert cache.get() == "value"
        assert now[0] == 105.0  # loaded once
