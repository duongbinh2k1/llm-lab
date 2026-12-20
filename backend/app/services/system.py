"""Health and machine information for the Lab page."""

from __future__ import annotations

import threading
import time
from typing import Final

from app.domain.views import HealthView, SystemView
from app.execution.registry import RunnerRegistry
from app.execution.system_probe import SystemProbe
from app.grading.quiz.registry import GraderRegistry

CACHE_TTL_S: Final = 15.0


class SystemService:
    def __init__(self, probe: SystemProbe, graders: GraderRegistry, runners: RunnerRegistry) -> None:
        self._probe = probe
        self._graders = graders
        self._runners = runners
        self._lock = threading.Lock()
        self._cached: tuple[float, SystemView] | None = None

    def health(self) -> HealthView:
        return HealthView(status="ok", question_types=self._graders.types(), runners=self._runners.names())

    def system(self) -> SystemView:
        """Probing spawns several processes, so results are cached briefly."""
        with self._lock:
            now = time.monotonic()
            if self._cached is None or now - self._cached[0] > CACHE_TTL_S:
                self._cached = (now, self._probe.snapshot())
            return self._cached[1]
