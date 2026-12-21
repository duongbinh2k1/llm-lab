import hashlib  # noqa: F401 (you will need hashlib.sha1)
import zlib  # noqa: F401 (and zlib.decompress)
from collections.abc import Iterable
from pathlib import Path

TREE_MODE = "040000"


def object_id(kind: str, data: bytes) -> str:
    """SHA-1 of the header `<kind> <size>\\0` followed by data, as 40 lowercase hex digits."""
    raise NotImplementedError


def blob_id(data: bytes) -> str:
    raise NotImplementedError


def tree_id(entries: Iterable[tuple[str, str, str]]) -> str:
    """entries: (mode as `git ls-tree` prints it, name, 40-hex oid), in any order."""
    raise NotImplementedError


def commit_id(tree: str, parents: list[str], author: str, committer: str, message: str) -> str:
    raise NotImplementedError


def read_loose_object(git_dir: Path, oid: str) -> tuple[str, bytes]:
    """(kind, data) of a loose object; ValueError if its size or hash does not match."""
    raise NotImplementedError


if __name__ == "__main__":
    hello = blob_id(b"hello\n")
    print("blob  hello\\n       ", hello)  # ce013625030ba8dba906f756967f9e9ca394464a
    tree = tree_id([("100644", "a.txt", hello)])
    print("tree  a.txt          ", tree)
    print(
        "commit first         ", commit_id(tree, [], "A <a@x> 1767200400 +0700", "A <a@x> 1767200400 +0700", "first\n")
    )
