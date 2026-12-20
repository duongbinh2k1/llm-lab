"""Time is injected so streaks and timestamps are testable."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

Clock = Callable[[], datetime]  # returns an aware datetime in the learner's local timezone
