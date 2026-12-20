"""Read-side use cases: roadmap, module, lesson and dashboard views, plus marking a lesson read.

The completion rule lives here and only here: a lesson is done when it has been read, every question has
been answered correctly at least once, and every exercise has passed at least once (docs/03, "Ref").
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from app.content.repository import ContentRepository
from app.domain.clock import Clock
from app.domain.content import Lesson, Module, Question, Section
from app.domain.errors import ContentError, NotFound
from app.domain.refs import exercise_ref, milestone_ref, quiz_ref, read_ref
from app.domain.views import (
    DashboardView,
    ExerciseView,
    ItemState,
    LessonLink,
    LessonStatus,
    LessonSummaryView,
    LessonView,
    MilestoneView,
    ModuleView,
    PhaseView,
    Progress,
    QuestionView,
    RoadmapView,
    SectionStatus,
    SectionView,
)
from app.grading.quiz.registry import GraderRegistry
from app.services.activity import ONE_DAY, activity_window, current_streak
from app.services.catalog import listed_lesson
from app.storage.repositories import ItemProgress, MilestoneRepository, ProgressRepository

ACTIVITY_DAYS: Final = 14
_UNTOUCHED: Final = ItemProgress(attempts=0, passed=False)

States = Mapping[str, ItemProgress]


@dataclass(frozen=True)
class _LessonEntry:
    module: Module
    lesson: Lesson
    refs: tuple[str, ...]

    def progress(self, states: States) -> Progress:
        return Progress.of(sum(states.get(ref, _UNTOUCHED).passed for ref in self.refs), len(self.refs))

    def status(self, states: States) -> LessonStatus:
        progress = self.progress(states)
        if progress.total and progress.done == progress.total:
            return "done"
        return "in_progress" if any(ref in states for ref in self.refs) else "not_started"

    def link(self) -> LessonLink:
        return LessonLink(
            module_id=self.module.id, module_title=self.module.title, lesson_id=self.lesson.id, title=self.lesson.title
        )


class LearningService:
    def __init__(
        self,
        content: ContentRepository,
        progress: ProgressRepository,
        milestones: MilestoneRepository,
        graders: GraderRegistry,
        clock: Clock,
    ) -> None:
        self._content = content
        self._progress = progress
        self._milestones = milestones
        self._graders = graders
        self._clock = clock

    # --- commands --------------------------------------------------------------

    def mark_read(self, module: str, lesson: str) -> None:
        listed_lesson(self._content, module, lesson)
        self._progress.record_attempt(read_ref(module, lesson), "read", passed=True, at=self._clock())

    # --- queries ---------------------------------------------------------------

    def roadmap(self) -> RoadmapView:
        entries = self._catalog()
        states = self._states(entries)
        by_module = _group_by_module(entries)
        phases = tuple(
            _phase_view(phase.id, phase.title, tuple(_section_view(s, by_module, states) for s in phase.sections))
            for phase in self._content.roadmap().phases
        )
        return RoadmapView(progress=_total(entries, states), phases=phases)

    def module(self, module_id: str) -> ModuleView:
        module = self._content.module(module_id)
        entries = self._module_entries(module)
        states = self._states(entries)
        done = self._milestones.done_refs()
        return ModuleView(
            id=module.id,
            title=module.title,
            summary=module.summary,
            section=module.section,
            tag=module.tag,
            estimated_hours=module.estimated_hours,
            prerequisites=module.prerequisites,
            progress=_total(entries, states),
            lessons=tuple(_lesson_summary(entry, states) for entry in entries),
            milestones=tuple(
                MilestoneView(index=i, text=text, done=milestone_ref(module.id, i) in done)
                for i, text in enumerate(module.milestones)
            ),
        )

    def lesson(self, module_id: str, lesson_id: str) -> LessonView:
        module = self._content.module(module_id)
        lesson = listed_lesson(self._content, module_id, lesson_id)
        questions = self._content.questions(module_id, lesson_id)
        entry = _LessonEntry(module, lesson, _item_refs(module.id, lesson, questions))
        states = self._progress.states(entry.refs)
        prev_link, next_link = self._neighbours(module, lesson_id)
        return LessonView(
            module_id=module.id,
            module_title=module.title,
            id=lesson.id,
            title=lesson.title,
            summary=lesson.summary,
            estimated_minutes=lesson.estimated_minutes,
            objectives=lesson.objectives,
            theory=self._content.theory(module_id, lesson_id),
            read=states.get(read_ref(module.id, lesson.id), _UNTOUCHED).passed,
            status=entry.status(states),
            progress=entry.progress(states),
            questions=tuple(self._question_view(module.id, lesson.id, q, states) for q in questions),
            exercises=tuple(self._exercise_view(module.id, lesson, e, states) for e in lesson.exercises),
            prev=prev_link,
            next=next_link,
        )

    def dashboard(self) -> DashboardView:
        entries = self._catalog()
        states = self._states(entries)
        today = self._clock().date()
        resume = _resume(entries, states)
        next_up = next((e for e in entries if e.status(states) != "done" and e is not resume), None)
        return DashboardView(
            progress=_total(entries, states),
            lessons=Progress.of(sum(e.status(states) == "done" for e in entries), len(entries)),
            milestones=self._milestone_progress(entries),
            streak=current_streak(self._progress.active_days(), today),
            activity=activity_window(
                self._progress.activity(today - (ACTIVITY_DAYS - 1) * ONE_DAY), today, ACTIVITY_DAYS
            ),
            resume=resume.link() if resume else None,
            next_up=next_up.link() if next_up else None,
        )

    # --- catalog ---------------------------------------------------------------

    def _catalog(self) -> tuple[_LessonEntry, ...]:
        """Every lesson of every written module, in roadmap order."""
        modules = (self._section_module(s.id, s.module) for s in self._content.roadmap().sections() if s.module)
        return tuple(entry for module in modules for entry in self._module_entries(module))

    def _section_module(self, section_id: str, module_id: str) -> Module:
        try:
            return self._content.module(module_id)
        except NotFound as exc:
            raise ContentError(f"roadmap section '{section_id}' points to missing module '{module_id}'") from exc

    def _module_entries(self, module: Module) -> tuple[_LessonEntry, ...]:
        return tuple(self._entry(module, lesson_id) for lesson_id in module.lessons)

    def _entry(self, module: Module, lesson_id: str) -> _LessonEntry:
        lesson = self._content.lesson(module.id, lesson_id)
        return _LessonEntry(
            module, lesson, _item_refs(module.id, lesson, self._content.questions(module.id, lesson_id))
        )

    def _states(self, entries: tuple[_LessonEntry, ...]) -> States:
        return self._progress.states(ref for entry in entries for ref in entry.refs)

    # --- helpers ---------------------------------------------------------------

    def _neighbours(self, module: Module, lesson_id: str) -> tuple[LessonLink | None, LessonLink | None]:
        order = module.lessons
        index = order.index(lesson_id)
        prev_link = self._entry(module, order[index - 1]).link() if index > 0 else None
        next_link = self._entry(module, order[index + 1]).link() if index + 1 < len(order) else None
        return prev_link, next_link

    def _milestone_progress(self, entries: tuple[_LessonEntry, ...]) -> Progress:
        modules = {e.module.id: e.module for e in entries}.values()
        valid = {milestone_ref(m.id, i) for m in modules for i in range(len(m.milestones))}
        return Progress.of(len(valid & self._milestones.done_refs()), len(valid))

    def _question_view(self, module: str, lesson: str, question: Question, states: States) -> QuestionView:
        grader = self._graders.get(question.type)
        return QuestionView(
            id=question.id,
            type=question.type,
            prompt=question.prompt,
            hint=question.hint,
            data=grader.public_view(question),
            state=_state(states, quiz_ref(module, lesson, question.id)),
        )

    def _exercise_view(self, module: str, lesson: Lesson, exercise_id: str, states: States) -> ExerciseView:
        exercise = self._content.exercise(module, lesson.id, exercise_id)
        return ExerciseView(
            id=exercise.id,
            title=exercise.title,
            kind=exercise.kind,
            runner=exercise.runner,
            instructions=exercise.instructions,
            files=self._content.exercise_files(module, lesson.id, exercise_id, "starter"),
            editable=exercise.files,
            entry=exercise.entry_file,
            hint_count=len(exercise.hints),
            state=_state(states, exercise_ref(module, lesson.id, exercise_id)),
        )


def _item_refs(module: str, lesson: Lesson, questions: tuple[Question, ...]) -> tuple[str, ...]:
    """What must be completed for a lesson to be done. Change the completion rule here."""
    return (
        read_ref(module, lesson.id),
        *(quiz_ref(module, lesson.id, q.id) for q in questions),
        *(exercise_ref(module, lesson.id, e) for e in lesson.exercises),
    )


def _state(states: States, ref: str) -> ItemState:
    item = states.get(ref, _UNTOUCHED)
    return ItemState(attempts=item.attempts, passed=item.passed)


def _total(entries: tuple[_LessonEntry, ...], states: States) -> Progress:
    return sum((e.progress(states) for e in entries), Progress.of(0, 0))


def _group_by_module(entries: tuple[_LessonEntry, ...]) -> Mapping[str, tuple[_LessonEntry, ...]]:
    grouped: dict[str, list[_LessonEntry]] = {}
    for entry in entries:
        grouped.setdefault(entry.module.id, []).append(entry)
    return {module: tuple(items) for module, items in grouped.items()}


def _lesson_summary(entry: _LessonEntry, states: States) -> LessonSummaryView:
    return LessonSummaryView(
        id=entry.lesson.id,
        title=entry.lesson.title,
        summary=entry.lesson.summary,
        estimated_minutes=entry.lesson.estimated_minutes,
        status=entry.status(states),
        progress=entry.progress(states),
    )


def _section_view(section: Section, by_module: Mapping[str, tuple[_LessonEntry, ...]], states: States) -> SectionView:
    entries = by_module.get(section.module, ()) if section.module else ()
    progress = _total(entries, states)
    return SectionView(
        id=section.id,
        title=section.title,
        tag=section.tag,
        summary=section.summary,
        topics=section.topics,
        project=section.project,
        milestones=section.milestones,
        module=section.module,
        status=_section_status(section, entries, progress, states),
        progress=progress,
    )


def _section_status(
    section: Section, entries: tuple[_LessonEntry, ...], progress: Progress, states: States
) -> SectionStatus:
    if section.module is None:
        return "outline"
    if progress.total and progress.done == progress.total:
        return "done"
    return "in_progress" if any(e.status(states) != "not_started" for e in entries) else "not_started"


def _phase_view(phase_id: str, title: str, sections: tuple[SectionView, ...]) -> PhaseView:
    progress = sum((s.progress for s in sections), Progress.of(0, 0))
    return PhaseView(id=phase_id, title=title, progress=progress, sections=sections)


def _resume(entries: tuple[_LessonEntry, ...], states: States) -> _LessonEntry | None:
    """The most recently touched lesson that is not done yet (ties go to the later lesson in the course)."""
    candidates = [
        (touched, index, entry)
        for index, entry in enumerate(entries)
        if entry.status(states) != "done" and (touched := _last_touched(entry, states)) is not None
    ]
    return max(candidates)[2] if candidates else None


def _last_touched(entry: _LessonEntry, states: States) -> datetime | None:
    times = [state.last_attempt_at for ref in entry.refs if (state := states.get(ref)) and state.last_attempt_at]
    return max(times, default=None)
