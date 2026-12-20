"""Notes per lesson and module milestones."""

from __future__ import annotations

from app.content.repository import ContentRepository
from app.domain.clock import Clock
from app.domain.errors import NotFound
from app.domain.refs import note_ref
from app.domain.views import NoteEntry, NotesView, NoteView
from app.services.catalog import listed_lesson
from app.storage.repositories import MilestoneRepository, NotesRepository


class JournalService:
    def __init__(
        self,
        content: ContentRepository,
        notes: NotesRepository,
        milestones: MilestoneRepository,
        clock: Clock,
    ) -> None:
        self._content = content
        self._notes = notes
        self._milestones = milestones
        self._clock = clock

    def notes(self) -> NotesView:
        return NotesView(
            notes=tuple(NoteEntry(ref=n.ref, body=n.body, updated_at=n.updated_at) for n in self._notes.all())
        )

    def note(self, module: str, lesson: str) -> NoteView:
        listed_lesson(self._content, module, lesson)
        return NoteView(body=self._notes.get(note_ref(module, lesson)) or "")

    def save_note(self, module: str, lesson: str, body: str) -> None:
        """An empty (or whitespace-only) body deletes the note."""
        listed_lesson(self._content, module, lesson)
        ref = note_ref(module, lesson)
        if body.strip():
            self._notes.put(ref, body, self._clock())
        else:
            self._notes.delete(ref)

    def set_milestone(self, module: str, index: int, done: bool) -> None:
        milestones = self._content.module(module).milestones
        if not 0 <= index < len(milestones):
            raise NotFound(f"milestone {index} not found in module '{module}'")
        self._milestones.set_done(module, index, done, self._clock())
