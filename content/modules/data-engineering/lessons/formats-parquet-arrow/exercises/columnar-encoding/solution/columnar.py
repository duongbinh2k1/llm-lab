"""What makes a columnar file small and cheap to scan: bit packing and the RLE hybrid, dictionary encoding, lists stored
as offsets or as levels, and statistics that say which row groups a filter can skip. The bytes are those of the Parquet
specification, so pyarrow reads what these functions write and they read what pyarrow writes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from parquet_file import (
    BYTE_ARRAY,
    INT32,
    PLAIN,
    RLE_DICTIONARY,
    EncodedColumn,
    Page,
    read_pages,
    read_varint,
    write_file,
    write_varint,
)

IntArray = NDArray[np.int64]
Number = int | float
Operator = Literal["==", "!=", "<", "<=", ">", ">=", "is_null"]

GROUP = 8  # bit-packed runs hold whole groups of eight values
MAX_WIDTH = 32  # bits; the largest width of a dictionary index
OPERATORS = ("==", "!=", "<", "<=", ">", ">=", "is_null")

# Definition levels of an optional list of required elements.
NULL_LIST, EMPTY_LIST, ELEMENT = 0, 1, 2


@dataclass(frozen=True)
class ListArray:
    """A column of token lists as Arrow keeps it in memory. Row i, for 0 <= i < length, is slot j = offset + i of the
    buffers: null when bit j of validity is 0 (the lowest bit of a byte comes first), otherwise
    values[offsets[j] : offsets[j + 1]]. validity is None when no row is null."""

    offsets: NDArray[np.int32]
    values: NDArray[np.int32]
    validity: bytes | None
    length: int
    offset: int = 0


@dataclass(frozen=True)
class Levels:
    """The same column as Parquet stores it. Every element, and every null or empty list, has one entry in repetition
    and in definition; only elements have a value."""

    repetition: IntArray  # 0 starts a new row, 1 continues the list
    definition: IntArray  # NULL_LIST, EMPTY_LIST or ELEMENT
    values: NDArray[np.int32]


@dataclass(frozen=True)
class Statistics:
    """What a footer says about one column in one row group. None means that the file does not say."""

    num_rows: int
    null_count: int | None
    minimum: Number | None
    maximum: Number | None


@dataclass(frozen=True)
class Predicate:
    column: str
    operator: Operator
    value: Number = 0  # not used by "is_null"

    def __post_init__(self) -> None:
        """Provided."""
        if self.operator not in OPERATORS:
            raise ValueError(f"unknown operator {self.operator!r}")
        if math.isnan(self.value):
            raise ValueError("statistics say nothing about NaN")


# ---------------------------------------------------------------- bits and runs


def check_values(values: NDArray[np.integer], width: int) -> IntArray:
    """Provided. values as a new int64 array. ValueError unless 0 <= width <= MAX_WIDTH, values has one dimension and
    every value fits in width bits (with width 0: every value is 0)."""
    if not 0 <= width <= MAX_WIDTH:
        raise ValueError(f"width must be between 0 and {MAX_WIDTH}")
    array = np.array(values, dtype=np.int64)
    if array.ndim != 1:
        raise ValueError("values must have one dimension")
    if array.size and (array.min() < 0 or array.max() >= 1 << width):
        raise ValueError(f"a value does not fit in {width} bits")
    return array


def bit_pack(values: NDArray[np.integer], width: int) -> bytes:
    """The values back to back, width bits each: value i takes the bits i * width to (i + 1) * width - 1 of the stream,
    its lowest bit first, and bit k of the stream is bit k % 8 of byte k // 8, counted from the lowest. The last byte is
    filled with zero bits, so the result has ceil(len(values) * width / 8) bytes. Errors: see check_values."""
    array = check_values(values, width)
    bits = array[:, None] >> np.arange(width) & 1
    return np.packbits(bits.astype(np.uint8).ravel(), bitorder="little").tobytes()


def bit_unpack(data: bytes, width: int, count: int) -> IntArray:
    """The first count values of a stream written by bit_pack; bytes after them are ignored. ValueError when count is
    negative, width is not in 0..MAX_WIDTH, or data holds fewer than count * width bits."""
    if count < 0 or not 0 <= width <= MAX_WIDTH:
        raise ValueError("count must not be negative and width must be in range")
    if len(data) * 8 < count * width:
        raise ValueError(f"{count} values of {width} bits do not fit in {len(data)} bytes")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")[: count * width]
    weights = np.int64(1) << np.arange(width, dtype=np.int64)
    return bits.reshape(count, width).astype(np.int64) @ weights


def hybrid_encode(values: NDArray[np.integer], width: int) -> bytes:
    """The RLE and bit-packing hybrid, without a length prefix. From the first value on, let run be the number of values
    equal to the current one, starting with it:

    - run >= GROUP, or run reaches the end of values and the previous step was not a bit-packed group: an RLE run,
      write_varint(run << 1) and then the value in ceil(width / 8) little-endian bytes. Go on after the run.
    - Otherwise the next GROUP values form a bit-packed group (zeros fill up a last group that is too short). Go on
      after the group. Groups that follow each other directly form one bit-packed run: write_varint(groups << 1 | 1),
      then bit_pack of all their values.

    No values give b"". Errors: see check_values."""
    array = check_values(values, width)
    out = bytearray()
    run_ends = np.append(np.flatnonzero(np.diff(array)) + 1, len(array))
    position = literal_start = 0
    while position < len(array):
        end = int(run_ends[np.searchsorted(run_ends, position, side="right")])
        group_open = position > literal_start
        if end - position < GROUP and (end < len(array) or group_open):
            position += GROUP
            continue
        out += _bit_packed_run(array[literal_start:position], width)
        out += write_varint(end - position << 1) + int(array[position]).to_bytes((width + 7) // 8, "little")
        position = literal_start = end
    return bytes(out + _bit_packed_run(array[literal_start:], width))


def _bit_packed_run(values: IntArray, width: int) -> bytes:
    if not len(values):
        return b""
    groups = (len(values) + GROUP - 1) // GROUP
    padded = np.zeros(groups * GROUP, dtype=np.int64)
    padded[: len(values)] = values
    return write_varint(groups << 1 | 1) + bit_pack(padded, width)


def hybrid_decode(data: bytes, width: int, count: int) -> IntArray:
    """The first count values of any valid sequence of runs, whichever way the writer cut it into runs. Only the last
    run read may hold more than is needed: the rest of it, and the bytes after it, are ignored. ValueError when a run
    has length 0, when data ends before count values were read or inside a run, when an RLE value does not fit in width
    bits, when count is negative, or when width is not in 0..MAX_WIDTH."""
    if count < 0 or not 0 <= width <= MAX_WIDTH:
        raise ValueError("count must not be negative and width must be in range")
    parts, position, missing = [np.zeros(0, dtype=np.int64)], 0, count
    while missing > 0:
        header, position = read_varint(data, position)
        packed, length = header & 1, header >> 1
        num_values = length * GROUP if packed else length
        num_bytes = length * width if packed else (width + 7) // 8
        body = data[position : position + num_bytes]
        if length == 0 or len(body) < num_bytes:
            raise ValueError("empty or truncated run")
        taken = min(missing, num_values)
        if packed:
            parts.append(bit_unpack(body, width, taken))
        else:
            parts.append(np.full(taken, check_values(np.array([int.from_bytes(body, "little")]), width)[0]))
        position += num_bytes
        missing -= taken
    return np.concatenate(parts)


# ---------------------------------------------------------------- dictionary encoding


def dictionary_encode(values: Sequence[str]) -> tuple[tuple[str, ...], IntArray]:
    """The distinct values in the order in which they first appear, and for every value its index among them."""
    index: dict[str, int] = {}
    indices = [index.setdefault(value, len(index)) for value in values]
    return tuple(index), np.array(indices, dtype=np.int64)


def index_width(dictionary_size: int) -> int:
    """Provided. Bits per index: enough for dictionary_size - 1, at least 1, and 0 for an empty dictionary."""
    return 0 if dictionary_size == 0 else max(1, (dictionary_size - 1).bit_length())


def encode_strings(values: Sequence[str]) -> tuple[bytes, bytes, int]:
    """The two pages of a string column, and the size of its dictionary. The dictionary page holds each distinct value
    once, in PLAIN encoding: the number of its UTF-8 bytes as 4 little-endian bytes, then the bytes. The data page holds
    one byte with index_width(size), then hybrid_encode of the indices."""
    dictionary, indices = dictionary_encode(values)
    width = index_width(len(dictionary))
    texts = [text.encode() for text in dictionary]
    page = b"".join(len(text).to_bytes(4, "little") + text for text in texts)
    return page, bytes([width]) + hybrid_encode(indices, width), len(dictionary)


def decode_strings(dictionary_page: bytes, data_page: bytes, count: int) -> list[str]:
    """The count values of a column written as by encode_strings; the width is read from the data page, not computed.
    ValueError when a page is truncated or an index is outside the dictionary."""
    dictionary, position = [], 0
    while position < len(dictionary_page):
        start = position + 4
        position = start + int.from_bytes(dictionary_page[position:start], "little")
        if position > len(dictionary_page):
            raise ValueError("the dictionary page is truncated")
        dictionary.append(dictionary_page[start:position].decode())
    if not data_page:
        raise ValueError("the data page is empty")
    indices = hybrid_decode(data_page[1:], data_page[0], count)
    if count and indices.max() >= len(dictionary):
        raise ValueError("an index is outside the dictionary")
    return [dictionary[i] for i in indices]


# ---------------------------------------------------------------- lists: offsets in memory, levels on disk


def list_array(rows: Sequence[Sequence[int] | None]) -> ListArray:
    """The rows as one ListArray with offset 0. offsets has len(rows) + 1 entries and starts at 0; a null row takes no
    room in values. validity has ceil(len(rows) / 8) bytes, unused bits 0, and is None when no row is null."""
    lengths = [0 if row is None else len(row) for row in rows]
    offsets = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)]).astype(np.int32)
    values = np.array([token for row in rows if row is not None for token in row], dtype=np.int32)
    valid = np.array([row is not None for row in rows], dtype=np.int64)
    return ListArray(offsets, values, None if valid.all() else bit_pack(valid, 1), len(rows))


def slice_rows(array: ListArray, start: int, stop: int) -> ListArray:
    """The rows start to stop - 1 without copying: the result refers to the very same buffers. ValueError unless
    0 <= start <= stop <= array.length."""
    if not 0 <= start <= stop <= array.length:
        raise ValueError("the slice is outside the array")
    return replace(array, offset=array.offset + start, length=stop - start)


def get_row(array: ListArray, i: int) -> NDArray[np.int32] | None:
    """Row i as a view of array.values, or None for a null row. IndexError unless 0 <= i < array.length."""
    if not 0 <= i < array.length:
        raise IndexError(i)
    slot = array.offset + i
    if array.validity is not None and not array.validity[slot // 8] >> slot % 8 & 1:
        return None
    return array.values[array.offsets[slot] : array.offsets[slot + 1]]


def list_to_levels(array: ListArray) -> Levels:
    """The rows of array, and nothing outside them, as levels. A null list is one entry (0, NULL_LIST), an empty list
    one entry (0, EMPTY_LIST), a list of n elements n entries with definition ELEMENT and repetition 0, 1, 1, ... The
    bytes that offsets may reserve for a null row are not elements."""
    repetition: list[int] = []
    definition: list[int] = []
    values = [np.zeros(0, dtype=np.int32)]
    for i in range(array.length):
        row = get_row(array, i)
        if row is None or not len(row):
            repetition.append(0)
            definition.append(NULL_LIST if row is None else EMPTY_LIST)
            continue
        repetition += [0] + [1] * (len(row) - 1)
        definition += [ELEMENT] * len(row)
        values.append(row)
    return Levels(np.array(repetition, dtype=np.int64), np.array(definition, dtype=np.int64), np.concatenate(values))


def levels_to_list(levels: Levels) -> ListArray:
    """The inverse of list_to_levels: a ListArray equal to list_array of the same rows. ValueError when the two level
    arrays have different lengths, a repetition level is not 0 or 1, a definition level is not NULL_LIST, EMPTY_LIST or
    ELEMENT (a file whose elements may be null has a fourth level), the first repetition level is not 0, an entry that
    continues a list (repetition 1) or the entry before it is not an ELEMENT, or the number of values is not the number
    of ELEMENT entries."""
    repetition, definition = levels.repetition, levels.definition
    if len(repetition) != len(definition):
        raise ValueError("the level arrays have different lengths")
    if not np.isin(repetition, (0, 1)).all() or not np.isin(definition, (NULL_LIST, EMPTY_LIST, ELEMENT)).all():
        raise ValueError("a level is out of range")
    if len(levels.values) != np.count_nonzero(definition == ELEMENT):
        raise ValueError("the number of values does not match the definition levels")
    continues = np.flatnonzero(repetition == 1)
    if len(repetition) and repetition[0] != 0:
        raise ValueError("the first entry must start a row")
    if (definition[continues] != ELEMENT).any() or (definition[continues - 1] != ELEMENT).any():
        raise ValueError("only an element can continue a list of elements")
    starts = np.flatnonzero(repetition == 0)
    elements_before = np.concatenate([[0], np.cumsum(definition == ELEMENT)])
    offsets = elements_before[np.append(starts, len(definition))].astype(np.int32)
    valid = (definition[starts] != NULL_LIST).astype(np.int64)
    validity = None if valid.all() else bit_pack(valid, 1)
    return ListArray(offsets, np.array(levels.values, dtype=np.int32), validity, len(starts))


# ---------------------------------------------------------------- statistics and pruning


def compute_statistics(values: NDArray[np.number], valid: NDArray[np.bool_]) -> Statistics:
    """The statistics of one column of one row group. valid[i] is False when row i is null, whatever values[i] holds.
    Neither nulls nor NaN take part in minimum and maximum; both bounds are None when nothing else is left. Bounds are
    Python numbers (array.item()), so that a large int64 is not rounded. ValueError when the shapes differ or do not
    have one dimension."""
    if values.ndim != 1 or values.shape != valid.shape:
        raise ValueError("values and valid must be one-dimensional and of the same length")
    present = values[valid]
    comparable = present[~np.isnan(present)]
    nulls = len(values) - len(present)
    if not len(comparable):
        return Statistics(len(values), nulls, None, None)
    return Statistics(len(values), nulls, comparable.min().item(), comparable.max().item())


def may_match(stats: Statistics, predicate: Predicate) -> bool:
    """False when the statistics prove that no row of the group satisfies the predicate, otherwise True. These rules
    decide what is proved:

    - "is_null" is satisfied by nulls. A null satisfies no other predicate.
    - NaN satisfies "!=" and no other comparison, as in NumPy.
    - minimum and maximum are bounds: every value that is neither null nor NaN lies between them, but a value equal to a
      bound need not exist unless the two bounds are equal. A bound that is None or NaN says nothing; the other one
      still does.
    - null_count None says nothing; it does not mean 0.
    - Statistics do not say whether there are NaN. Only bounds that are int exclude them.

    So the result is False in exactly these cases: null_count is 0, for "is_null"; all rows are null, for the other
    operators; the bounds exclude the value; and, for "!=", both bounds are int and equal to the value. Compare Python
    numbers as they are: float() would round a large int.
    The reader must compare in the same way: NumPy rounds 0.1 to float32 before it compares it with a float32 array."""
    if predicate.operator == "is_null":
        return stats.null_count != 0
    if stats.null_count == stats.num_rows:
        return False
    low = _bound(stats.minimum, -math.inf)
    high = _bound(stats.maximum, math.inf)
    value = predicate.value
    if predicate.operator == "!=":
        return not (low == high == value and isinstance(low, int))
    outcomes = {
        "==": low <= value <= high,
        "<": low < value,
        "<=": low <= value,
        ">": high > value,
        ">=": high >= value,
    }
    return outcomes[predicate.operator]


def _bound(value: Number | None, unknown: float) -> Number:
    return unknown if value is None or math.isnan(value) else value


def prune(groups: Sequence[Mapping[str, Statistics]], predicates: Sequence[Predicate]) -> list[int]:
    """The numbers of the row groups that a reader must open, in order, when a row must satisfy all predicates.
    groups[g] maps a column to its statistics; a column that is missing from it says nothing. No predicates keep every
    group."""
    return [
        g
        for g, stats in enumerate(groups)
        if all(p.column not in stats or may_match(stats[p.column], p) for p in predicates)
    ]


# ---------------------------------------------------------------- a real file


def strings_column(name: str, values: Sequence[str]) -> EncodedColumn:
    """Provided. A required string column for parquet_file.write_file."""
    dictionary, data, size = encode_strings(values)
    return EncodedColumn(name, BYTE_ARRAY, len(values), 0, data, RLE_DICTIONARY, dictionary, size)


def lists_column(name: str, array: ListArray) -> EncodedColumn:
    """Provided. An optional list of int32 for parquet_file.write_file."""
    levels = list_to_levels(array)
    count = len(levels.definition)
    return EncodedColumn(
        name,
        INT32,
        count,
        count - len(levels.values),
        levels.values.astype("<i4").tobytes(),
        PLAIN,
        is_list=True,
        repetition_levels=hybrid_encode(levels.repetition, 1),
        definition_levels=hybrid_encode(levels.definition, 2),
    )


def main() -> None:
    languages = ["vi", "en", "vi", "vi", "code", "en", "vi", "vi"] + ["vi"] * 12 + ["en"] * 2
    tokens = [[5, 7], None, [], [7, 7, 9]] + [[1]] * 18
    file = write_file([strings_column("lang", languages), lists_column("tokens", list_array(tokens))], len(languages))
    page: Page = read_pages(file, 0)[1]
    print("data page of lang:", page.body.hex(" "))
    print("bytes in the file:", len(file))


if __name__ == "__main__":
    main()
