import ast
import inspect
import os
import random
import subprocess
import zlib
from pathlib import Path

import git_objects
import pytest
from git_objects import blob_id, commit_id, object_id, read_loose_object, tree_id

AUTHOR = ("Ada Lovelace", "ada@example.com", "1767200400 +0700")
COMMITTER = ("Bo Committer", "bo@example.com", "1767204000 +0000")
ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": AUTHOR[0],
    "GIT_AUTHOR_EMAIL": AUTHOR[1],
    "GIT_AUTHOR_DATE": AUTHOR[2],
    "GIT_COMMITTER_NAME": COMMITTER[0],
    "GIT_COMMITTER_EMAIL": COMMITTER[1],
    "GIT_COMMITTER_DATE": COMMITTER[2],
}


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, env=os.environ | ENV)
    return tmp_path


def git(repo: Path, *args: str, stdin: bytes = b"") -> str:
    done = subprocess.run(["git", *args], cwd=repo, input=stdin, capture_output=True, check=True, env=os.environ | ENV)
    return done.stdout.decode().strip()


def test_hello_blob():
    assert blob_id(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert object_id("blob", b"hello\n") == blob_id(b"hello\n")


def test_blobs_match_git(repo):
    rng = random.Random(7)
    samples = [b"", b"\0\0\0", "tiếng Việt\n".encode(), bytes(rng.randrange(256) for _ in range(5000))]
    for data in samples:
        assert blob_id(data) == git(repo, "hash-object", "--stdin", stdin=data)


def test_other_kinds_use_their_own_header(repo):
    data = b"object ce013625030ba8dba906f756967f9e9ca394464a\ntype blob\ntag v1\ntagger A <a@x> 0 +0000\n\nv1\n"
    assert object_id("tag", data) == git(repo, "hash-object", "-t", "tag", "--stdin", "--literally", stdin=data)


def mktree(repo: Path, entries: list[tuple[str, str, str]]) -> str:
    kinds = {"040000": "tree", "160000": "commit"}
    lines = "".join(f"{mode} {kinds.get(mode, 'blob')} {oid}\t{name}\n" for mode, name, oid in entries)
    return git(repo, "mktree", "--missing", stdin=lines.encode())


def test_tree_with_all_modes_matches_git(repo):
    a, b, link = blob_id(b"a\n"), blob_id(b"#!/bin/sh\n"), blob_id(b"target")
    sub = tree_id([("100644", "x.py", a)])
    commit = "1" * 40
    entries = [
        ("100755", "run.sh", b),
        ("100644", "README.md", a),
        ("120000", "latest", link),
        ("040000", "src", sub),
        ("160000", "vendor", commit),
    ]
    assert tree_id(entries) == mktree(repo, entries)


def test_tree_order_treats_subtrees_as_ending_in_slash(repo):
    file_id, sub = blob_id(b"x\n"), tree_id([("100644", "b", blob_id(b"y\n"))])
    entries = [
        ("100644", "a0", file_id),
        ("040000", "a", sub),
        ("100644", "a.txt", file_id),
        ("100644", "a-b", file_id),
    ]
    expected = mktree(repo, entries)
    assert tree_id(entries) == expected
    assert tree_id(list(reversed(entries))) == expected, "the result must not depend on the input order"


def test_tree_order_when_one_file_name_prefixes_another(repo):
    file_id, sub = blob_id(b"x\n"), tree_id([("100644", "b", blob_id(b"y\n"))])
    entries = [
        ("100644", "a.txt", file_id),
        ("100644", "a", file_id),
        ("100644", "a-b", file_id),
        ("040000", "a0", sub),
    ]
    assert tree_id(entries) == mktree(repo, entries), "only subtrees get the extra '/' when sorting"


def test_tree_rejects_bad_names():
    oid = blob_id(b"")
    for bad in ("", "a/b", "a\0b"):
        with pytest.raises(ValueError):
            tree_id([("100644", bad, oid)])
    with pytest.raises(ValueError):
        tree_id([("100644", "same", oid), ("100755", "same", oid)])


def test_empty_tree():
    assert tree_id([]) == "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def test_commits_match_git(repo):
    tree = mktree(repo, [("100644", "a.txt", blob_id(b"hello\n"))])
    author = f"{AUTHOR[0]} <{AUTHOR[1]}> {AUTHOR[2]}"
    committer = f"{COMMITTER[0]} <{COMMITTER[1]}> {COMMITTER[2]}"
    root = git(repo, "commit-tree", tree, "-m", "first")
    assert commit_id(tree, [], author, committer, "first\n") == root
    child = git(repo, "commit-tree", tree, "-p", root, "-m", "second\n\nwith a body")
    assert commit_id(tree, [root], author, committer, "second\n\nwith a body\n") == child
    merge = git(repo, "commit-tree", tree, "-p", child, "-p", root, "-m", "merge")
    assert commit_id(tree, [child, root], author, committer, "merge\n") == merge
    assert commit_id(tree, [root, child], author, committer, "merge\n") != merge, "parent order is part of the commit"


def test_reads_objects_git_wrote(repo):
    data = b"loss=1,25\n" * 100
    oid = git(repo, "hash-object", "-w", "--stdin", stdin=data)
    assert read_loose_object(repo / ".git", oid) == ("blob", data)
    tree = mktree(repo, [("100644", "log.txt", oid)])
    kind, body = read_loose_object(repo / ".git", tree)
    assert kind == "tree" and body.startswith(b"100644 log.txt\0") and body.endswith(bytes.fromhex(oid))


def write_raw(repo: Path, oid: str, raw: bytes) -> None:
    path = repo / ".git" / "objects" / oid[:2] / oid[2:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zlib.compress(raw))


def test_rejects_corrupt_objects(repo):
    oid = blob_id(b"hello\n")
    write_raw(repo, oid, b"blob 6\0jello\n")
    with pytest.raises(ValueError):
        read_loose_object(repo / ".git", oid)
    write_raw(repo, oid, b"blob 9\0hello\n")
    with pytest.raises(ValueError):
        read_loose_object(repo / ".git", oid)


def test_does_not_call_git():
    tree = ast.parse(inspect.getsource(git_objects))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] + [getattr(node, "module", None) or ""]
            banned = {"subprocess", "os", "git", "pygit2", "dulwich"} & {n.split(".")[0] for n in names}
            assert not banned, f"compute the ids yourself; do not import {sorted(banned)}"
