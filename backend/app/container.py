"""Composition root: the only place concrete classes are constructed and wired together."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from functools import partial

from app.content.repository import ContentRepository
from app.domain.clock import Clock
from app.execution.registry import RunnerRegistry
from app.execution.registry import default_registry as default_runners
from app.execution.system_probe import SystemProbe
from app.execution.terminal import PtyTerminal
from app.grading.quiz.registry import GraderRegistry
from app.grading.quiz.registry import default_registry as default_graders
from app.services.bundle import Services
from app.services.exercises import ExerciseEvaluator, ExerciseService
from app.services.journal import JournalService
from app.services.learning import LearningService
from app.services.quiz import QuizService
from app.services.system import SystemService
from app.services.terminal import TerminalService
from app.settings import Settings
from app.storage.db import Database
from app.storage.repositories import MilestoneRepository, NotesRepository, ProgressRepository


def local_now() -> datetime:
    return datetime.now().astimezone()


@dataclass(frozen=True)
class Container:
    settings: Settings
    database: Database
    content: ContentRepository
    graders: GraderRegistry
    runners: RunnerRegistry
    evaluator: ExerciseEvaluator
    services: Services

    def start(self) -> None:
        """Prepare on-disk state: data and workspace folders, schema migrations."""
        self.settings.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.database.migrate()


def build_content_tools(settings: Settings) -> tuple[ContentRepository, GraderRegistry, RunnerRegistry]:
    """The pieces `verify_content` needs, without a database."""
    return (
        ContentRepository(settings.content_dir),
        default_graders(),
        default_runners(settings.python_executable, settings.cpp_compiler, settings.cuda_compiler),
    )


def build_evaluator(settings: Settings, content: ContentRepository, runners: RunnerRegistry) -> ExerciseEvaluator:
    return ExerciseEvaluator(content, runners, settings.runs_dir, settings.run_timeout_s, settings.max_concurrent_runs)


def build_container(settings: Settings, clock: Clock = local_now) -> Container:
    database = Database(settings.database_path)
    content, graders, runners = build_content_tools(settings)
    progress = ProgressRepository(database)
    milestones = MilestoneRepository(database)
    evaluator = build_evaluator(settings, content, runners)
    services = Services(
        learning=LearningService(content, progress, milestones, graders, clock),
        quiz=QuizService(content, progress, graders, clock),
        exercises=ExerciseService(content, evaluator, progress, clock),
        journal=JournalService(content, NotesRepository(database), milestones, clock),
        system=SystemService(SystemProbe(settings.python_executable, settings.workspace_dir), graders, runners),
        terminals=TerminalService(
            partial(PtyTerminal.spawn, settings.shell, settings.workspace_dir), settings.max_terminals
        ),
    )
    return Container(settings, database, content, graders, runners, evaluator, services)
