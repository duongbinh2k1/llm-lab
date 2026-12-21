import ast
import inspect
import os
import random
import subprocess
import time

import history
import pytest
from history import ancestors, is_ancestor, merge_bases, range_commits

ENV = os.environ | {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "a",
    "GIT_AUTHOR_EMAIL": "a@x",
    "GIT_AUTHOR_DATE": "1767200400 +0000",
    "GIT_COMMITTER_NAME": "a",
    "GIT_COMMITTER_EMAIL": "a@x",
    "GIT_COMMITTER_DATE": "1767200400 +0000",
}
EXAMPLE = {"A": [], "B": ["A"], "C": ["B"], "D": ["B"], "E": ["D"], "F": ["C", "E"]}
# Criss-cross: X and Y each merge the other's tip, so X2 and Y2 have two merge bases.
CRISS_CROSS = {"R": [], "X": ["R"], "Y": ["R"], "X2": ["X", "Y"], "Y2": ["Y", "X"]}


def test_example_graph():
    assert ancestors(EXAMPLE, "E") == {"A", "B", "D", "E"}
    assert ancestors(EXAMPLE, "F") == set(EXAMPLE)
    assert merge_bases(EXAMPLE, "C", "E") == {"B"}
    assert range_commits(EXAMPLE, "C", "E") == {"D", "E"}
    assert range_commits(EXAMPLE, "E", "C") == {"C"}
    assert is_ancestor(EXAMPLE, "C", "F") and is_ancestor(EXAMPLE, "E", "F")
    assert not is_ancestor(EXAMPLE, "C", "E")


def test_ancestor_of_itself():
    assert is_ancestor(EXAMPLE, "D", "D")
    assert merge_bases(EXAMPLE, "D", "D") == {"D"}
    assert range_commits(EXAMPLE, "D", "D") == set()


def test_one_side_is_an_ancestor():
    assert merge_bases(EXAMPLE, "B", "E") == {"B"}
    assert merge_bases(EXAMPLE, "F", "C") == {"C"}


def test_criss_cross_has_two_merge_bases():
    assert merge_bases(CRISS_CROSS, "X2", "Y2") == {"X", "Y"}


def test_unrelated_histories():
    graph = {"A": [], "B": ["A"], "P": [], "Q": ["P"]}
    assert merge_bases(graph, "B", "Q") == set()
    assert range_commits(graph, "B", "Q") == {"P", "Q"}


def test_unknown_commit():
    for call in (
        lambda: ancestors(EXAMPLE, "Z"),
        lambda: is_ancestor(EXAMPLE, "Z", "F"),
        lambda: merge_bases(EXAMPLE, "C", "Z"),
        lambda: range_commits(EXAMPLE, "Z", "C"),
    ):
        with pytest.raises(ValueError):
            call()


def test_deep_history_is_fast_and_not_recursive():
    n = 5_000
    graph: dict[str, list[str]] = {"c0": []}
    for i in range(1, n):
        graph[f"c{i}"] = [f"c{i - 1}"]
    graph["left"] = [f"c{n - 1}"]
    graph["right"] = [f"c{n - 1}"]
    start = time.monotonic()
    assert merge_bases(graph, "left", "right") == {f"c{n - 1}"}
    assert range_commits(graph, "left", "right") == {"right"}
    assert is_ancestor(graph, "c0", "right")
    assert len(ancestors(graph, "left")) == n + 1
    elapsed = time.monotonic() - start
    assert elapsed < 1.0, f"{elapsed:.1f}s for 5 000 commits: avoid comparing every pair of common ancestors"


def git(repo, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True, env=ENV).stdout.strip()


@pytest.fixture(scope="module")
def real_repo(tmp_path_factory):
    """A random history with branches and merges, built with plumbing, read back with rev-list."""
    repo = tmp_path_factory.mktemp("repo")
    git(repo, "init", "-q")
    tree = git(repo, "mktree")
    rng = random.Random(11)
    commits: list[str] = []
    for i in range(80):
        if not commits:
            parent_ids: list[str] = []
        elif len(commits) > 3 and rng.random() < 0.25:
            parent_ids = rng.sample(commits, 2)
        else:
            parent_ids = [rng.choice(commits[-6:])]
        args = [arg for p in parent_ids for arg in ("-p", p)]
        commits.append(git(repo, "commit-tree", tree, *args, "-m", f"c{i}"))
    graph = {}
    for line in git(repo, "rev-list", "--parents", *commits).splitlines():
        commit, *parent_ids = line.split()
        graph[commit] = parent_ids
    return repo, graph, commits, rng


def test_matches_git_on_a_real_history(real_repo):
    repo, graph, commits, rng = real_repo
    for _ in range(40):
        a, b = rng.sample(commits, 2)
        expected_bases = set(git(repo, "merge-base", "--all", a, b).split())
        assert merge_bases(graph, a, b) == expected_bases, (a, b)
        assert range_commits(graph, a, b) == set(git(repo, "rev-list", f"{a}..{b}").split())
        ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=repo, env=ENV, check=False)
        assert is_ancestor(graph, a, b) == (ancestor.returncode == 0)


def test_does_not_call_git():
    for node in ast.walk(ast.parse(inspect.getsource(history))):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = {alias.name.split(".")[0] for alias in node.names} | {
                (getattr(node, "module", "") or "").split(".")[0]
            }
            assert not names & {"subprocess", "os", "git", "pygit2", "dulwich"}, "work on the graph, do not call git"
