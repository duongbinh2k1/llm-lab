"""View DTOs: exactly what the API returns (docs/04-api.md). Field names are the JSON contract."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from app.domain.content import ExerciseKind, Tag
from app.domain.execution import CheckReport

LessonStatus = Literal["not_started", "in_progress", "done"]
SectionStatus = Literal["outline", "not_started", "in_progress", "done"]


class _View(BaseModel):
    model_config = ConfigDict(frozen=True)


class Progress(_View):
    done: int
    total: int
    percent: int

    @classmethod
    def of(cls, done: int, total: int) -> Progress:
        percent = round(100 * done / total) if total else 0
        return cls(done=done, total=total, percent=percent)

    def __add__(self, other: Progress) -> Progress:
        return Progress.of(self.done + other.done, self.total + other.total)


# --- roadmap -----------------------------------------------------------------


class SectionView(_View):
    id: str
    title: str
    tag: Tag
    summary: str
    topics: tuple[str, ...]
    project: str
    milestones: tuple[str, ...]
    module: str | None
    status: SectionStatus
    progress: Progress


class PhaseView(_View):
    id: str
    title: str
    progress: Progress
    sections: tuple[SectionView, ...]


class RoadmapView(_View):
    progress: Progress
    phases: tuple[PhaseView, ...]


# --- module and lesson -------------------------------------------------------


class LessonLink(_View):
    module_id: str
    module_title: str
    lesson_id: str
    title: str


class LessonSummaryView(_View):
    id: str
    title: str
    summary: str
    estimated_minutes: int
    status: LessonStatus
    progress: Progress


class MilestoneView(_View):
    index: int
    text: str
    done: bool


class ModuleView(_View):
    id: str
    title: str
    summary: str
    section: str
    tag: Tag
    estimated_hours: float
    prerequisites: tuple[str, ...]
    progress: Progress
    lessons: tuple[LessonSummaryView, ...]
    milestones: tuple[MilestoneView, ...]


class ItemState(_View):
    attempts: int
    passed: bool


class QuestionView(_View):
    """A question with every answer-bearing field removed by its grader."""

    id: str
    type: str
    prompt: str
    hint: str | None
    data: Mapping[str, Any]
    state: ItemState


class ExerciseView(_View):
    id: str
    title: str
    kind: ExerciseKind
    runner: str
    instructions: str
    files: Mapping[str, str]
    editable: tuple[str, ...]
    entry: str
    hint_count: int
    state: ItemState


class LessonView(_View):
    module_id: str
    module_title: str
    id: str
    title: str
    summary: str
    estimated_minutes: int
    objectives: tuple[str, ...]
    theory: str
    read: bool
    status: LessonStatus
    progress: Progress
    questions: tuple[QuestionView, ...]
    exercises: tuple[ExerciseView, ...]
    prev: LessonLink | None
    next: LessonLink | None


# --- dashboard ---------------------------------------------------------------


class ActivityDay(_View):
    day: date
    count: int


class DashboardView(_View):
    progress: Progress
    lessons: Progress
    milestones: Progress
    streak: int
    activity: tuple[ActivityDay, ...]
    resume: LessonLink | None
    next_up: LessonLink | None


# --- practice ----------------------------------------------------------------


class AnswerResult(_View):
    correct: bool
    explanation: str
    reveal: Any
    attempts: int


class CheckResult(_View):
    passed: bool
    report: CheckReport
    attempts: int


class HintView(_View):
    hint: str


class SolutionView(_View):
    files: Mapping[str, str]


# --- journal -----------------------------------------------------------------


class NoteEntry(_View):
    ref: str
    body: str
    updated_at: datetime


class NotesView(_View):
    notes: tuple[NoteEntry, ...]


class NoteView(_View):
    body: str


# --- system ------------------------------------------------------------------


class HealthView(_View):
    status: Literal["ok"]
    question_types: tuple[str, ...]
    runners: tuple[str, ...]


class GpuInfo(_View):
    name: str
    memory_total_mb: int | None
    driver_version: str | None


class GpuStats(_View):
    """One GPU right now; a field is None when `nvidia-smi` reports it as not available."""

    index: int
    name: str
    utilization_percent: int | None
    memory_used_mb: int | None
    memory_total_mb: int | None
    temperature_c: int | None
    power_w: float | None
    power_limit_w: float | None


class GpuStatsView(_View):
    gpus: tuple[GpuStats, ...]


class SystemView(_View):
    """`cpu_count` and `memory_total_mb` describe the machine (in a container: the VM); the `*_limit` fields are
    the container's own caps from cgroup v2, None when there is none or it cannot be read."""

    python: str
    platform: str
    cpu_count: int | None
    cpu_limit: float | None
    memory_total_mb: int | None
    memory_limit_mb: int | None
    gpus: tuple[GpuInfo, ...]
    torch: str | None
    torch_cuda: str | None
    tools: Mapping[str, str | None]
