from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import Exercises, Quiz
from app.api.schemas import AnswerBody, FilesBody, ScratchBody
from app.domain.execution import ProcessResult
from app.domain.views import AnswerResult, CheckResult, HintView, SolutionView

router = APIRouter(tags=["practice"])

_EXERCISE = "/modules/{module}/lessons/{lesson}/exercises/{exercise}"


@router.post("/modules/{module}/lessons/{lesson}/questions/{question}/answer", response_model=AnswerResult)
def answer(module: str, lesson: str, question: str, body: AnswerBody, quiz: Quiz) -> AnswerResult:
    return quiz.answer(module, lesson, question, body.answer)


@router.post(f"{_EXERCISE}/run", response_model=ProcessResult)
def run(module: str, lesson: str, exercise: str, body: FilesBody, exercises: Exercises) -> ProcessResult:
    return exercises.run(module, lesson, exercise, body.files)


@router.post(f"{_EXERCISE}/check", response_model=CheckResult)
def check(module: str, lesson: str, exercise: str, body: FilesBody, exercises: Exercises) -> CheckResult:
    return exercises.check(module, lesson, exercise, body.files)


@router.get(f"{_EXERCISE}/hints/{{index}}", response_model=HintView)
def hint(module: str, lesson: str, exercise: str, index: int, exercises: Exercises) -> HintView:
    return exercises.hint(module, lesson, exercise, index)


@router.get(f"{_EXERCISE}/solution", response_model=SolutionView)
def solution(module: str, lesson: str, exercise: str, exercises: Exercises) -> SolutionView:
    return exercises.solution(module, lesson, exercise)


@router.post("/scratch/run", response_model=ProcessResult)
def scratch(body: ScratchBody, exercises: Exercises) -> ProcessResult:
    return exercises.scratch(body.language, body.code)
