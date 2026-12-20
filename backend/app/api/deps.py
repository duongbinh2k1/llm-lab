"""FastAPI dependencies: hand each router the service it needs, built once by the composition root."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from app.services.bundle import Services
from app.services.exercises import ExerciseService
from app.services.journal import JournalService
from app.services.learning import LearningService
from app.services.quiz import QuizService
from app.services.system import SystemService


def services(request: Request) -> Services:
    bundle: Services = request.app.state.services
    return bundle


def _learning(request: Request) -> LearningService:
    return services(request).learning


def _quiz(request: Request) -> QuizService:
    return services(request).quiz


def _exercises(request: Request) -> ExerciseService:
    return services(request).exercises


def _journal(request: Request) -> JournalService:
    return services(request).journal


def _system(request: Request) -> SystemService:
    return services(request).system


Learning = Annotated[LearningService, Depends(_learning)]
Quiz = Annotated[QuizService, Depends(_quiz)]
Exercises = Annotated[ExerciseService, Depends(_exercises)]
Journal = Annotated[JournalService, Depends(_journal)]
System = Annotated[SystemService, Depends(_system)]
