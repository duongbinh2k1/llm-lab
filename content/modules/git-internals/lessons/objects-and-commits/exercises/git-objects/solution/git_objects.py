import hashlib
import zlib
from collections.abc import Iterable
from pathlib import Path

TREE_MODE = "040000"


def object_id(kind: str, data: bytes) -> str:
    """SHA-1 of the header `<kind> <size>\\0` followed by data, as 40 lowercase hex digits."""
    return hashlib.sha1(f"{kind} {len(data)}".encode() + b"\0" + data).hexdigest()


def blob_id(data: bytes) -> str:
    return object_id("blob", data)


def _sort_key(entry: tuple[str, bytes, bytes]) -> bytes:
    mode, name, _ = entry
    # Git compares a subtree as if its name ended with "/": `a.txt` < `a/` < `a0`.
    return name + b"/" if mode == TREE_MODE else name


def tree_id(entries: Iterable[tuple[str, str, str]]) -> str:
    """entries: (mode as `git ls-tree` prints it, name, 40-hex oid), in any order."""
    encoded = [(mode, name.encode(), bytes.fromhex(oid)) for mode, name, oid in entries]
    names = [name for _, name, _ in encoded]
    if any(not name or b"/" in name or b"\0" in name for name in names):
        raise ValueError("a tree entry name must be non-empty and contain no '/' or NUL")
    if len(set(names)) != len(names):
        raise ValueError("duplicate name in tree")
    body = b"".join(
        mode.lstrip("0").encode() + b" " + name + b"\0" + raw for mode, name, raw in sorted(encoded, key=_sort_key)
    )
    return object_id("tree", body)


def commit_id(tree: str, parents: list[str], author: str, committer: str, message: str) -> str:
    lines = [f"tree {tree}", *(f"parent {parent}" for parent in parents), f"author {author}", f"committer {committer}"]
    return object_id("commit", ("\n".join(lines) + "\n\n" + message).encode())


def read_loose_object(git_dir: Path, oid: str) -> tuple[str, bytes]:
    """(kind, data) of a loose object; ValueError if its size or hash does not match."""
    raw = zlib.decompress((git_dir / "objects" / oid[:2] / oid[2:]).read_bytes())
    header, _, data = raw.partition(b"\0")
    kind, _, size = header.decode().partition(" ")
    if int(size) != len(data):
        raise ValueError(f"header says {size} bytes, object holds {len(data)}")
    if object_id(kind, data) != oid:
        raise ValueError(f"object content does not hash to {oid}")
    return kind, data


if __name__ == "__main__":
    hello = blob_id(b"hello\n")
    print("blob  hello\\n       ", hello)  # ce013625030ba8dba906f756967f9e9ca394464a
    tree = tree_id([("100644", "a.txt", hello)])
    print("tree  a.txt          ", tree)
    print(
        "commit first         ", commit_id(tree, [], "A <a@x> 1767200400 +0700", "A <a@x> 1767200400 +0700", "first\n")
    )
