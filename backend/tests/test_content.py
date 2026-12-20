from __future__ import annotations

from pathlib import Path

import pytest

from app.content.directives import find_directives
from app.content.repository import ContentRepository
from app.domain.errors import ContentError, InvalidInput, NotFound


@pytest.fixture
def repo(content_dir: Path) -> ContentRepository:
    return ContentRepository(content_dir)


class TestRepository:
    def test_loads_the_whole_tree(self, repo: ContentRepository) -> None:
        assert [s.id for s in repo.roadmap().sections()] == ["sample-section", "outline-section"]
        assert repo.module("sample").lessons == ("basics",)
        assert repo.lesson("sample", "basics").exercises == ("add",)
        assert len(repo.questions("sample", "basics")) == 7
        assert repo.exercise("sample", "basics", "add").runner == "python"
        assert set(repo.exercise_files("sample", "basics", "add", "tests")) == {"test_add.py"}

    def test_missing_items_are_not_found(self, repo: ContentRepository) -> None:
        with pytest.raises(NotFound):
            repo.module("nope")
        with pytest.raises(NotFound):
            repo.lesson("sample", "nope")
        with pytest.raises(NotFound):
            repo.question("sample", "basics", "nope")

    @pytest.mark.parametrize("bad", ["../etc", "Sample", "a/b", ""])
    def test_malformed_ids_are_rejected_before_touching_disk(self, repo: ContentRepository, bad: str) -> None:
        with pytest.raises(InvalidInput):
            repo.module(bad)

    def test_id_must_match_folder(self, repo: ContentRepository, content_dir: Path) -> None:
        path = content_dir / "modules/sample/lessons/basics/lesson.yaml"
        path.write_text(path.read_text().replace("id: basics", "id: other"))
        with pytest.raises(ContentError, match="does not match"):
            repo.lesson("sample", "basics")

    def test_broken_yaml_is_a_content_error(self, repo: ContentRepository, content_dir: Path) -> None:
        (content_dir / "modules/sample/module.yaml").write_text("id: [unclosed")
        with pytest.raises(ContentError, match="invalid YAML"):
            repo.module("sample")

    def test_edits_are_visible_without_restart(self, repo: ContentRepository, content_dir: Path) -> None:
        path = content_dir / "modules/sample/module.yaml"
        path.write_text(path.read_text().replace("title: Sample Module", "title: Renamed"))
        assert repo.module("sample").title == "Renamed"


class TestDirectives:
    def test_finds_reference_directives_with_line_numbers(self) -> None:
        found = find_directives('intro\n:::question q1\n\n:::widget roofline {"peak": 1}\n:::exercise e1\n')
        assert [(d.kind, d.target, d.line) for d in found] == [
            ("question", "q1", 2),
            ("widget", "roofline", 4),
            ("exercise", "e1", 5),
        ]
        assert found[1].props == {"peak": 1}

    def test_ignores_fenced_code(self) -> None:
        markdown = "```md\n:::question hidden\n```\n:::question shown\n"
        assert [d.target for d in find_directives(markdown)] == ["shown"]

    def test_reports_bad_widget_json(self) -> None:
        (directive,) = find_directives(":::widget w {not json}")
        assert directive.error is not None

    def test_callouts_are_not_references(self) -> None:
        assert find_directives(":::note\ntext\n:::") == ()

    def test_flags_a_directive_inside_a_callout(self) -> None:
        # The page renders a callout body as Markdown, so an embedded question there would never show.
        (inside, outside) = find_directives(":::tip\n:::question q1\n:::\n:::question q2\n")
        assert inside.error is not None
        assert "callout" in inside.error
        assert outside.error is None
