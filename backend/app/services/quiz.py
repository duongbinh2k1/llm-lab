"""Answering a quiz question: grade it and record the attempt."""

from __future__ import annotations

from app.content.repository import ContentRepository
from app.domain.clock import Clock
from app.domain.refs import quiz_ref
from app.domain.views import AnswerResult
from app.grading.quiz.registry import GraderRegistry
from app.services.catalog import listed_lesson
from app.storage.repositories import ProgressRepository


class QuizService:
    def __init__(
        self, content: ContentRepository, progress: ProgressRepository, graders: GraderRegistry, clock: Clock
    ) -> None:
        self._content = content
        self._progress = progress
        self._graders = graders
        self._clock = clock

    def answer(self, module: str, lesson: str, question_id: str, answer: object) -> AnswerResult:
        listed_lesson(self._content, module, lesson)
        question = self._content.question(module, lesson, question_id)
        outcome = self._graders.get(question.type).grade(question, answer)
        recorded = self._progress.record_attempt(
            quiz_ref(module, lesson, question.id), "quiz", passed=outcome.correct, at=self._clock()
        )
        return AnswerResult(
            correct=outcome.correct,
            explanation=question.explanation,
            reveal=outcome.reveal,
            attempts=recorded.attempts,
        )
