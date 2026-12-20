from __future__ import annotations

from fastapi import APIRouter, status

from app.api.deps import Learning
from app.domain.views import DashboardView, LessonView, ModuleView, RoadmapView

router = APIRouter(tags=["learning"])


@router.get("/dashboard", response_model=DashboardView)
def dashboard(learning: Learning) -> DashboardView:
    return learning.dashboard()


@router.get("/roadmap", response_model=RoadmapView)
def roadmap(learning: Learning) -> RoadmapView:
    return learning.roadmap()


@router.get("/modules/{module}", response_model=ModuleView)
def module(module: str, learning: Learning) -> ModuleView:
    return learning.module(module)


@router.get("/modules/{module}/lessons/{lesson}", response_model=LessonView)
def lesson(module: str, lesson: str, learning: Learning) -> LessonView:
    return learning.lesson(module, lesson)


@router.post("/modules/{module}/lessons/{lesson}/read", status_code=status.HTTP_204_NO_CONTENT)
def mark_read(module: str, lesson: str, learning: Learning) -> None:
    learning.mark_read(module, lesson)
