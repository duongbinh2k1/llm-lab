"""From Markdown documents to a prompt with numbered sources: chunks, index updates, budgeted context, citations.

Every chunk and passage keeps its character offsets: `texts[doc_id][start:end]` is always exactly its text.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace

CountTokens = Callable[[str], int]

HEADING = re.compile(r"(#{1,6}) +(.*\S)\s*")
CITATION = re.compile(r"\[(\d+)\]")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\s*\n\s*")
PATH_SEPARATOR = " > "


# ------------------------------------------------------------------------------------------------ provided
@dataclass(frozen=True)
class Block:
    """A piece of a document that must not be cut: a paragraph, list, table, code fence or display formula."""

    start: int
    end: int
    heading_path: tuple[str, ...]


@dataclass(frozen=True)
class Chunk:
    """The unit that is indexed, and after merging the passage that is read: `text` is `document[start:end]`."""

    doc_id: str
    start: int
    end: int
    heading_path: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class SyncPlan:
    """What to do to an index so that it holds exactly the current chunks. All fields are in the order of the inputs."""

    embed: tuple[str, ...]
    move: tuple[str, ...]
    delete: tuple[str, ...]


@dataclass(frozen=True)
class Segment:
    """A piece of the prompt. Only a segment with `is_template` may be encoded with special tokens enabled."""

    text: str
    is_template: bool


@dataclass(frozen=True)
class CitationReport:
    """Numbers cited, in order of first use, split by whether that passage was given; and sentences without any."""

    valid: tuple[int, ...]
    unknown: tuple[int, ...]
    uncited: tuple[str, ...]


def count_words(text: str) -> int:
    """A stand-in for a tokenizer: every run of letters and digits, and every other visible character, is one token."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def indexed_text(chunk: Chunk) -> str:
    """What the retriever sees: the heading path on its own line, then the text."""
    return "\n".join(filter(None, (PATH_SEPARATOR.join(chunk.heading_path), chunk.text)))


def _lines(text: str) -> list[tuple[int, str]]:
    """(offset, line without its newline) for every line of `text`."""
    lines, offset = [], 0
    for line in text.split("\n"):
        lines.append((offset, line))
        offset += len(line) + 1
    return lines


# ------------------------------------------------------------------------------------------------ chunks
def fixed_windows(doc_id: str, text: str, size: int, overlap: int) -> list[Chunk]:
    """Windows of `size` whitespace-separated words, each starting `size - overlap` words after the previous one.

    A window runs from the first character of its first word to the last character of its last word; its heading path is
    empty. The last window is the first one that reaches the last word. No words, no windows.
    ValueError unless size >= 1 and 0 <= overlap < size.
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    words = [match.span() for match in re.finditer(r"\S+", text)]
    chunks = []
    for first in range(0, len(words), size - overlap):
        last = min(first + size, len(words)) - 1
        start, end = words[first][0], words[last][1]
        chunks.append(Chunk(doc_id, start, end, (), text[start:end]))
        if last == len(words) - 1:
            break
    return chunks


def split_blocks(text: str) -> list[Block]:
    """The blocks of a Markdown document in order, without its headings and blank lines.

    - A line that starts with ``` opens a code fence, which runs to the next line that starts with ```, both included.
    - A line that is exactly $$ (ignoring outer spaces) opens a formula, which runs to the next such line, inclusive.
      Inside a fence or a formula nothing else has a meaning. One left open runs to the last non-blank line.
    - Elsewhere a line that fully matches HEADING ends the current block and changes the path: a heading of level n
      replaces the headings of level >= n above it. A blank line also ends the block. Any other run of lines is a block.
    A block starts at the first character of its first line and ends at the last character of its last line.
    """
    blocks: list[Block] = []
    path: dict[int, str] = {}
    start = end = -1
    closing = ""

    def close() -> None:
        nonlocal start, closing
        if start >= 0:
            blocks.append(Block(start, end, tuple(path.values())))
        start, closing = -1, ""

    for offset, line in _lines(text):
        marker = _marker(line)
        if closing:
            end = offset + len(line) if line.strip() else end
            if marker == closing:
                close()
            continue
        heading = HEADING.fullmatch(line)
        if heading or marker or not line.strip():
            close()
        if heading:
            level = len(heading[1])
            path = {n: title for n, title in path.items() if n < level} | {level: heading[2]}
        elif line.strip():
            start = offset if start < 0 else start
            end = offset + len(line)
            closing = marker
    close()
    return blocks


def _marker(line: str) -> str:
    """The delimiter this line opens or closes: a code fence, a display formula, or nothing."""
    if line.startswith("```"):
        return "```"
    return "$$" if line.strip() == "$$" else ""


def chunk_document(doc_id: str, text: str, max_tokens: int, count_tokens: CountTokens) -> list[Chunk]:
    """Packs consecutive blocks of one section (no heading in between) while they fit.

    A block joins the current chunk when `count_tokens(text[chunk start:block end]) <= max_tokens`; otherwise it starts
    a new one. A block is never cut, so a single block may exceed `max_tokens`. ValueError when max_tokens < 1.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    groups: list[Block] = []
    for block in split_blocks(text):
        previous = groups[-1] if groups else None
        if (
            previous
            and not _has_heading(text[previous.end : block.start])
            and count_tokens(text[previous.start : block.end]) <= max_tokens
        ):
            groups[-1] = replace(previous, end=block.end)
        else:
            groups.append(block)
    return [Chunk(doc_id, b.start, b.end, b.heading_path, text[b.start : b.end]) for b in groups]


def _has_heading(gap: str) -> bool:
    return bool(gap.strip())  # between two blocks there are only blank lines and headings


# ------------------------------------------------------------------------------------------------ index
def chunk_ids(chunks: Sequence[Chunk], model: str) -> list[str]:
    """One id per chunk: the SHA-256 hex digest of what its vector depends on, so equal ids mean a reusable vector.

    The digest is taken over `json.dumps([model, doc_id, indexed_text(chunk), n], ensure_ascii=False)` in UTF-8, where n
    counts the earlier chunks of the list with the same document and indexed text (0 for the first).
    """
    seen: dict[tuple[str, str], int] = {}
    ids = []
    for chunk in chunks:
        key = (chunk.doc_id, indexed_text(chunk))
        occurrence = seen.get(key, 0)
        seen[key] = occurrence + 1
        content = json.dumps([model, *key, occurrence], ensure_ascii=False)
        ids.append(hashlib.sha256(content.encode()).hexdigest())
    return ids


def plan_sync(stored: Mapping[str, tuple[int, int]], chunks: Sequence[Chunk], model: str) -> SyncPlan:
    """Compares an index (id -> stored offsets) with all chunks of the current documents.

    `embed`: ids missing from the index. `move`: ids present with other offsets, where only the metadata changes.
    `delete`: stored ids that no current chunk has. `embed` and `move` follow `chunks`, `delete` follows `stored`.
    """
    current = {
        chunk_id: (chunk.start, chunk.end) for chunk_id, chunk in zip(chunk_ids(chunks, model), chunks, strict=True)
    }
    return SyncPlan(
        embed=tuple(i for i in current if i not in stored),
        move=tuple(i for i, span in current.items() if i in stored and stored[i] != span),
        delete=tuple(i for i in stored if i not in current),
    )


def search_allowed(
    scores: Sequence[float],
    chunks: Sequence[Chunk],
    readers: Mapping[str, Collection[str]],
    groups: Collection[str],
    k: int,
) -> list[Chunk]:
    """The k best chunks among those the user may read, by decreasing score, equal scores in the order of `chunks`.

    A document is readable when `readers[doc_id]` shares a group with `groups`; one missing from `readers` is not.
    Fewer than k chunks are returned only when fewer are readable. ValueError when k < 1 or the lengths differ.
    """
    if k < 1 or len(scores) != len(chunks):
        raise ValueError("need k >= 1 and one score per chunk")
    allowed = [i for i, chunk in enumerate(chunks) if set(readers.get(chunk.doc_id, ())) & set(groups)]
    return [chunks[i] for i in sorted(allowed, key=lambda i: -scores[i])[:k]]


# ------------------------------------------------------------------------------------------------ context and prompt
def render_passage(number: int, passage: Chunk) -> str:
    """`[number] source`, then every line of the text behind "> ", each ending with a newline.

    The source is the heading path joined by PATH_SEPARATOR, or `doc_id` without headings. Lines are those of
    `str.splitlines`, which also breaks at a lone "\\r" or "\\u2028"; the lines of the source are joined by one space.
    So only a header can start a line with "[", and no document can pass for another source.
    """
    source = PATH_SEPARATOR.join(passage.heading_path) or passage.doc_id
    header = f"[{number}] {' '.join(source.splitlines())}\n"
    return header + "".join(f"> {line}\n" for line in passage.text.splitlines())


def add_passage(passages: Sequence[Chunk], chunk: Chunk, document: str) -> list[Chunk]:
    """`passages` with `chunk` merged into every passage it touches, or appended when it touches none.

    Two pieces touch when they have the same document and heading path and they overlap, or nothing but white space
    of `document`, possibly nothing at all, separates them. The merged passage spans all of them and takes the place of
    the first one.
    """

    def touches(passage: Chunk) -> bool:
        if (passage.doc_id, passage.heading_path) != (chunk.doc_id, chunk.heading_path):
            return False
        gap = document[min(passage.end, chunk.end) : max(passage.start, chunk.start)]
        return not gap.strip()

    near = [i for i, passage in enumerate(passages) if touches(passage)]
    if not near:
        return [*passages, chunk]
    parts = [chunk, *(passages[i] for i in near)]
    start, end = min(p.start for p in parts), max(p.end for p in parts)
    merged = replace(chunk, start=start, end=end, text=document[start:end])
    return [merged if i == near[0] else p for i, p in enumerate(passages) if i == near[0] or i not in near]


def assemble_context(
    ranked: Sequence[Chunk], texts: Mapping[str, str], budget: int, count_tokens: CountTokens
) -> list[Chunk]:
    """Passages to read, built by offering the chunks in rank order to `add_passage`.

    A chunk is kept when the whole context still costs at most `budget`, where the cost is the sum of
    `count_tokens(render_passage(number, passage))` over the passages numbered from 1. One that does not fit is skipped
    and the next is tried. ValueError when budget < 0.
    """
    if budget < 0:
        raise ValueError("budget must not be negative")
    passages: list[Chunk] = []
    for chunk in ranked:
        candidate = add_passage(passages, chunk, texts[chunk.doc_id])
        if sum(count_tokens(render_passage(n, p)) for n, p in enumerate(candidate, start=1)) <= budget:
            passages = candidate
    return passages


def render_prompt(instructions: str, passages: Sequence[Chunk], question: str) -> list[Segment]:
    """A ChatML prompt: a system turn, a user turn with the numbered passages then the question, a generation prompt.

    The concatenated text is these two pieces, one directly after the other:
    `<|im_start|>system\\n{instructions}<|im_end|>\\n`
    `<|im_start|>user\\n{passages}\\n{question}<|im_end|>\\n<|im_start|>assistant\\n`
    where `{passages}` joins `render_passage(1, ...)`, `render_passage(2, ...)`, ... There are always six segments:
    template, instructions, template, passages, "\\n" + question, template. The three template segments, the only ones
    with `is_template`, are `<|im_start|>system\\n`, `<|im_end|>\\n<|im_start|>user\\n` and
    `<|im_end|>\\n<|im_start|>assistant\\n`.
    """
    sources = "".join(render_passage(n, passage) for n, passage in enumerate(passages, start=1))
    return [
        Segment("<|im_start|>system\n", True),
        Segment(instructions, False),
        Segment("<|im_end|>\n<|im_start|>user\n", True),
        Segment(sources, False),
        Segment("\n" + question, False),
        Segment("<|im_end|>\n<|im_start|>assistant\n", True),
    ]


def check_citations(answer: str, n_passages: int) -> CitationReport:
    """Checks the `[n]` marks of an answer against the numbers 1..n_passages that the prompt contained.

    Sentences are the non-empty pieces of `answer.strip()` between SENTENCE_END matches, so every line counts on
    its own. ValueError when n_passages < 0.
    """
    if n_passages < 0:
        raise ValueError("n_passages must not be negative")
    cited = dict.fromkeys(int(number) for number in CITATION.findall(answer))
    sentences = [s for s in SENTENCE_END.split(answer.strip()) if s]
    return CitationReport(
        valid=tuple(n for n in cited if 1 <= n <= n_passages),
        unknown=tuple(n for n in cited if not 1 <= n <= n_passages),
        uncited=tuple(s for s in sentences if not CITATION.search(s)),
    )


def main() -> None:
    text = (
        "# Kho\n\n## Sao lưu\n\nBản sao lưu chạy lúc 2 giờ.\n\nNó được giữ 30 ngày.\n\n## Khôi phục\n\nGọi `restore`.\n"
    )
    chunks = chunk_document("ops", text, 24, count_words)
    print("chunks:", [(" > ".join(c.heading_path), c.start, c.end) for c in chunks])
    passages = assemble_context(chunks, {"ops": text}, 60, count_words)
    print("".join(s.text for s in render_prompt("Chỉ dùng các nguồn.", passages, "Giữ bao lâu?")))
    print(check_citations("Giữ 30 ngày [1]. Xem thêm [7]. Hết.", len(passages)))


if __name__ == "__main__":
    main()
