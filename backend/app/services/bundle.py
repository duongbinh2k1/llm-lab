"""The set of services the API layer is given. Routers depend on this, never on how it was built."""

from __future__ import annotations

from dataclasses import dataclass

from app.services.exercises import ExerciseService
from app.services.journal import JournalService
from app.services.learning import LearningService
from app.services.quiz import QuizService
from app.services.system import SystemService
from app.services.terminal import TerminalService


@dataclass(frozen=True)
class Services:
    learning: LearningService
    quiz: QuizService
    exercises: ExerciseService
    journal: JournalService
    system: SystemService
    terminals: TerminalService
