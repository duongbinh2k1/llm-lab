from __future__ import annotations

import re

import pytest
from layer_cache import build_context, cache_keys, is_ignored

LAB_IGNORE = [".git", "**/node_modules", "**/.venv", "**/__pycache__", "frontend/dist", "data", "**/.env*", "*.pem"]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (".git/HEAD", True),
        (".git/objects/ab/cdef", True),
        ("src/.git/HEAD", False),
        (".github/workflows/ci.yml", False),
        ("__pycache__/x.pyc", True),
        ("backend/app/__pycache__/main.cpython-312.pyc", True),
        ("frontend/node_modules/react/index.js", True),
        ("frontend/dist/index.html", True),
        ("frontend/distance.ts", False),
        ("data/train/shard-0.bin", True),
        ("database.py", False),
        ("backend/data/fixture.json", False),
        (".env", True),
        ("backend/.env.local", True),
        ("key.pem", True),
        ("certs/key.pem", False),
        ("backend/app/main.py", False),
    ],
)
def test_lab_ignore_file(path, expected):
    assert is_ignored(path, LAB_IGNORE) is expected


def test_question_mark_and_single_star():
    patterns = ["docs/*.md", "log?.txt"]
    assert is_ignored("docs/a.md", patterns)
    assert not is_ignored("docs/sub/a.md", patterns)
    assert is_ignored("log1.txt", patterns)
    assert not is_ignored("log10.txt", patterns)
    assert not is_ignored("log/.txt", patterns)


def test_double_star_in_the_middle():
    patterns = ["models/**/*.pt"]
    assert is_ignored("models/a.pt", patterns)
    assert is_ignored("models/run1/step/last.pt", patterns)
    assert not is_ignored("other/a.pt", patterns)


def test_slashes_around_patterns():
    assert is_ignored("build/out.o", ["/build/"])
    assert is_ignored("build/out.o", ["build/"])
    assert not is_ignored("src/build/out.o", ["/build"])


def test_negation_and_last_match_wins():
    assert not is_ignored("data/README.md", ["data", "!data/README.md"])
    assert is_ignored("data/train.bin", ["data", "!data/README.md"])
    assert is_ignored("data/README.md", ["!data/README.md", "data"])
    assert not is_ignored("notes.md", ["*.md", "!notes.md"])
    assert not is_ignored("x.py", [])


def test_build_context_skips_comments_and_blank_lines():
    files = {"a.py": b"a", "data/x": b"x", "#notes": b"n", "b.py": b"b"}
    text = "# large files\n\ndata\n   \n#notes\n"
    assert build_context(files, text) == {"a.py": b"a", "#notes": b"n", "b.py": b"b"}
    assert build_context(files) == files


PROJECT = {
    "pyproject.toml": b"[project]\n",
    "uv.lock": b"torch 2.8.0\n",
    "src/app/__init__.py": b"",
    "src/app/model.py": b"HIDDEN = 512\n",
    "tests/test_model.py": b"def test(): pass\n",
    "README.md": b"# app\n",
}
LAYERED = [
    "FROM docker.io/library/python:3.12-slim",
    "WORKDIR /app",
    "COPY pyproject.toml uv.lock ./",
    "RUN pip install uv && uv sync --frozen --no-install-project",
    "COPY src/ src/",
    'CMD ["python", "-m", "app.train"]',
]


def changed(steps, before, after, **kwargs):
    old, new = cache_keys(steps, before, **kwargs), cache_keys(steps, after, **kwargs)
    return [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b]


def test_keys_are_hex_and_distinct():
    keys = cache_keys(LAYERED, PROJECT)
    assert len(keys) == len(LAYERED)
    assert all(re.fullmatch(r"[0-9a-f]{16,}", key) for key in keys)
    assert len(set(keys)) == len(keys)


def test_keys_are_deterministic():
    shuffled = dict(reversed(list(PROJECT.items())))
    assert cache_keys(LAYERED, PROJECT) == cache_keys(LAYERED, shuffled) == cache_keys(list(LAYERED), dict(PROJECT))


def test_editing_code_rebuilds_from_the_code_copy():
    assert changed(LAYERED, PROJECT, PROJECT | {"src/app/model.py": b"HIDDEN = 1024\n"}) == [4, 5]


def test_editing_the_lock_rebuilds_the_install():
    assert changed(LAYERED, PROJECT, PROJECT | {"uv.lock": b"torch 2.9.0\n"}) == [2, 3, 4, 5]


def test_files_that_no_step_copies_do_not_matter():
    after = PROJECT | {"README.md": b"# changed\n", "tests/test_model.py": b"", "notes.txt": b"new"}
    assert changed(LAYERED, PROJECT, after) == []


def test_new_file_inside_a_copied_directory():
    assert changed(LAYERED, PROJECT, PROJECT | {"src/app/utils.py": b"x = 1\n"}) == [4, 5]


def test_deleting_a_copied_file():
    after = {path: content for path, content in PROJECT.items() if path != "src/app/__init__.py"}
    assert changed(LAYERED, PROJECT, after) == [4, 5]


def test_copy_everything():
    steps = ["FROM python:3.12", "COPY . .", "RUN pip install -e ."]
    assert changed(steps, PROJECT, PROJECT | {"README.md": b"# new\n"}) == [1, 2]


def test_content_not_names_alone():
    steps = ["FROM python:3.12", "COPY . ."]
    assert cache_keys(steps, {"a": b"bc"}) != cache_keys(steps, {"ab": b"c"})
    assert cache_keys(steps, {"a": b"1", "b": b"2"}) != cache_keys(steps, {"a": b"2", "b": b"1"})
    assert cache_keys(steps, {"a": b"1"}) != cache_keys(steps, {"b": b"1"})


def test_run_key_is_only_the_command():
    steps = ["FROM ubuntu:24.04", "RUN apt-get update", "RUN apt-get install -y git"]
    assert changed(steps, PROJECT, {"anything": b"else"}) == []
    assert cache_keys(steps, PROJECT)[1] != cache_keys(["FROM ubuntu:24.04", "RUN apt-get update -q"], PROJECT)[1]


def test_instruction_change_rebuilds_the_rest():
    edited = [*LAYERED[:3], "RUN pip install uv && uv sync --frozen", *LAYERED[4:]]
    old, new = cache_keys(LAYERED, PROJECT), cache_keys(edited, PROJECT)
    assert old[:3] == new[:3]
    assert all(a != b for a, b in zip(old[3:], new[3:], strict=True))


def test_base_image_change_rebuilds_everything():
    edited = ["FROM docker.io/library/python:3.13-slim", *LAYERED[1:]]
    assert all(a != b for a, b in zip(cache_keys(LAYERED, PROJECT), cache_keys(edited, PROJECT), strict=True))


def test_copy_forms():
    base = ["FROM python:3.12"]
    for source in ("src", "src/", "./src"):
        steps = [*base, f"COPY {source} /app/src/"]
        assert changed(steps, PROJECT, PROJECT | {"src/app/model.py": b"x"}) == [1], source
        assert changed(steps, PROJECT, PROJECT | {"tests/test_model.py": b"x"}) == [], source
        with_sibling = PROJECT | {"src_old/legacy.py": b"old"}
        assert changed(steps, with_sibling, with_sibling | {"src_old/legacy.py": b"x"}) == [], "src is not src_old"
    glob = [*base, "COPY *.toml ./"]
    assert changed(glob, PROJECT, PROJECT | {"uv.lock": b"other"}) == []
    assert changed(glob, PROJECT, PROJECT | {"pyproject.toml": b"other"}) == [1]
    nested = [*base, "COPY src/**/*.py /app/"]
    assert changed(nested, PROJECT, PROJECT | {"tests/test_model.py": b"other"}) == []
    assert changed(nested, PROJECT, PROJECT | {"src/app/model.py": b"other"}) == [1]


def test_copy_flags_and_other_stages():
    with_chown = ["FROM python:3.12", "COPY --chown=lab:lab src/ /app/src/"]
    assert changed(with_chown, PROJECT, PROJECT | {"src/app/model.py": b"x"}) == [1]
    from_stage = ["FROM python:3.12", "COPY --from=builder /out /app/out"]
    assert changed(from_stage, PROJECT, {}) == []


def test_copy_of_missing_or_ignored_file():
    with pytest.raises(ValueError):
        cache_keys(["FROM python:3.12", "COPY requirements.txt ./"], PROJECT)
    context = build_context(PROJECT | {".env": b"KEY=1"}, ".env\n")
    with pytest.raises(ValueError):
        cache_keys(["FROM python:3.12", "COPY .env ./"], context)


def test_build_args():
    steps = ["FROM python:3.12", "RUN echo start", "ARG TORCH=2.8.0", "RUN pip install torch==$TORCH"]
    default = cache_keys(steps, PROJECT)
    assert default == cache_keys(steps, PROJECT, build_args={"TORCH": "2.8.0"})
    other = cache_keys(steps, PROJECT, build_args={"TORCH": "2.9.0"})
    assert default[:2] == other[:2] and default[2] != other[2] and default[3] != other[3]
    no_default = ["FROM python:3.12", "ARG TOKEN", "RUN echo hi"]
    assert cache_keys(no_default, PROJECT) != cache_keys(no_default, PROJECT, build_args={"TOKEN": "x"})
    assert cache_keys(no_default, PROJECT) == cache_keys(no_default, PROJECT, build_args={"OTHER": "x"})


@pytest.mark.parametrize(
    "steps",
    [
        [],
        ["RUN echo hi"],
        ["FROM a", "FROM b"],
        ["FROM a", "HEALTHCHECK CMD true"],
        ["FROM a", "COPY onlyone"],
    ],
)
def test_invalid_containerfiles(steps):
    with pytest.raises(ValueError):
        cache_keys(steps, PROJECT)


def test_lowercase_keywords():
    upper = cache_keys(["FROM python:3.12", "COPY src/ src/"], PROJECT)
    lower = cache_keys(["from python:3.12", "copy src/ src/"], PROJECT)
    assert len(lower) == 2 and changed(["from python:3.12", "copy src/ src/"], PROJECT, PROJECT) == []
    assert len(upper) == 2
