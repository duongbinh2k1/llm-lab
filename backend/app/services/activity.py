"""Pure calendar arithmetic for the dashboard: streaks and the recent-activity strip."""

from __future__ import annotations

from collections.abc import Mapping, Set
from datetime import date, timedelta

from app.domain.views import ActivityDay

ONE_DAY = timedelta(days=1)


def current_streak(active_days: Set[date], today: date) -> int:
    """Consecutive active days ending today, or ending yesterday if today has no activity yet."""
    day = today if today in active_days else today - ONE_DAY
    streak = 0
    while day in active_days:
        streak += 1
        day -= ONE_DAY
    return streak


def activity_window(counts: Mapping[date, int], today: date, days: int) -> tuple[ActivityDay, ...]:
    """One entry per day, oldest first, ending today; days without activity count 0."""
    first = today - (days - 1) * ONE_DAY
    return tuple(ActivityDay(day=first + i * ONE_DAY, count=counts.get(first + i * ONE_DAY, 0)) for i in range(days))
