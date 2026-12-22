"""Health and machine information for the Lab page."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Final

from app.domain.views import GpuStatsView, HealthView, SystemView
from app.execution.registry import RunnerRegistry
from app.execution.system_probe import SystemProbe
from app.grading.quiz.registry import GraderRegistry

CACHE_TTL_S: Final = 15.0
# The panel polls GPU load every few seconds; a short cache keeps several open tabs to one nvidia-smi a second.
GPU_STATS_TTL_S: Final = 1.0


class _TtlCache[T]:
    """The last value of `load`, recomputed once it is older than `ttl_s`; thread-safe."""

    def __init__(self, load: Callable[[], T], ttl_s: float) -> None:
        self._load = load
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._cached: tuple[float, T] | None = None

    def get(self) -> T:
        with self._lock:
            if self._cached is None or time.monotonic() - self._cached[0] > self._ttl_s:
                value = self._load()
                # Stamped after loading: a load slower than the TTL must not leave the next caller a stale entry.
                self._cached = (time.monotonic(), value)
            return self._cached[1]


class SystemService:
    def __init__(self, probe: SystemProbe, graders: GraderRegistry, runners: RunnerRegistry) -> None:
        self._graders = graders
        self._runners = runners
        # Probing spawns several processes, so results are cached briefly.
        self._system = _TtlCache(probe.snapshot, CACHE_TTL_S)
        self._gpu_stats = _TtlCache(lambda: GpuStatsView(gpus=probe.gpu_stats()), GPU_STATS_TTL_S)

    def health(self) -> HealthView:
        return HealthView(status="ok", question_types=self._graders.types(), runners=self._runners.names())

    def system(self) -> SystemView:
        return self._system.get()

    def gpu_stats(self) -> GpuStatsView:
        return self._gpu_stats.get()
