from __future__ import annotations

from fastapi import APIRouter, status

from app.api.deps import Journal
from app.api.schemas import MilestoneBody, NoteBody
from app.domain.views import NotesView, NoteView

router = APIRouter(tags=["journal"])


@router.get("/notes", response_model=NotesView)
def notes(journal: Journal) -> NotesView:
    return journal.notes()


@router.get("/notes/{module}/{lesson}", response_model=NoteView)
def note(module: str, lesson: str, journal: Journal) -> NoteView:
    return journal.note(module, lesson)


@router.put("/notes/{module}/{lesson}", status_code=status.HTTP_204_NO_CONTENT)
def save_note(module: str, lesson: str, body: NoteBody, journal: Journal) -> None:
    journal.save_note(module, lesson, body.body)


@router.put("/modules/{module}/milestones/{index}", status_code=status.HTTP_204_NO_CONTENT)
def set_milestone(module: str, index: int, body: MilestoneBody, journal: Journal) -> None:
    journal.set_milestone(module, index, body.done)
