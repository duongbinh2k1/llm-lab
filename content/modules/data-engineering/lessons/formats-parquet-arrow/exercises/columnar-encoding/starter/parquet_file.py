"""Read-only helper: the parts of a Parquet file that are not the subject of the exercise. It reads the pages of one
column from an uncompressed file, and wraps encoded page bodies in a file that pyarrow can open. Headers and footer are
structs of the Thrift compact protocol; the field numbers come from parquet.thrift, parquet-format 2.12.0."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

MAGIC = b"PAR1"
CREATED_BY = "llm-lab columnar-encoding"

INT32, BYTE_ARRAY = 1, 6  # physical types
REQUIRED, OPTIONAL, REPEATED = 0, 1, 2
PLAIN, RLE, RLE_DICTIONARY = 0, 3, 8  # encodings
DATA_PAGE, DICTIONARY_PAGE, DATA_PAGE_V2 = 0, 2, 3
UTF8, LIST = 0, 3  # converted types

I32, I64, BINARY, LIST_TYPE, STRUCT = 5, 6, 8, 9, 12  # wire types of the compact protocol


@dataclass(frozen=True)
class Page:
    """One page as it lies in the file. The levels of a data page of version 2 are cut off, both without a length
    prefix; those of a page of version 1 stay in the body."""

    kind: str  # "dictionary", "data" or "data_v2"
    num_values: int  # nulls and empty lists included
    encoding: int
    repetition_levels: bytes
    definition_levels: bytes
    body: bytes


@dataclass(frozen=True)
class EncodedColumn:
    """A column chunk ready to be written: at most one dictionary page and one data page of version 2."""

    name: str
    physical_type: int
    num_values: int  # level entries, or rows for a flat column
    num_nulls: int  # entries without a value in the data
    data: bytes
    encoding: int
    dictionary: bytes | None = None
    dictionary_size: int = 0
    is_list: bool = False  # an optional list of required elements; otherwise a required flat column
    repetition_levels: bytes = b""
    definition_levels: bytes = b""


# ---------------------------------------------------------------- Thrift compact protocol


def write_varint(value: int) -> bytes:
    """ULEB128: seven bits per byte, the lowest first; the high bit says that another byte follows."""
    if value < 0:
        raise ValueError("a varint is not negative")
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def read_varint(data: bytes, position: int) -> tuple[int, int]:
    """The varint that starts at position, and the position after it. ValueError when data ends inside it."""
    value = shift = 0
    while position < len(data):
        byte = data[position]
        position += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, position
        shift += 7
    raise ValueError("the data ends inside a varint")


def _read_value(data: bytes, position: int, wire_type: int) -> tuple[object, int]:
    if wire_type in (4, I32, I64):
        raw, position = read_varint(data, position)
        return raw >> 1 ^ -(raw & 1), position
    if wire_type == 3:
        return data[position], position + 1
    if wire_type == 7:
        return struct.unpack_from("<d", data, position)[0], position + 8
    if wire_type == BINARY:
        length, position = read_varint(data, position)
        return data[position : position + length], position + length
    if wire_type in (LIST_TYPE, 10):
        return _read_list(data, position)
    if wire_type == STRUCT:
        return _read_struct(data, position)
    raise ValueError(f"unsupported wire type {wire_type}")


def _read_list(data: bytes, position: int) -> tuple[list[object], int]:
    header = data[position]
    size, position = header >> 4, position + 1
    if size == 15:
        size, position = read_varint(data, position)
    items: list[object] = []
    for _ in range(size):
        if header & 0x0F in (1, 2):  # a boolean in a list takes one byte
            items.append(data[position] == 1)
            position += 1
        else:
            item, position = _read_value(data, position, header & 0x0F)
            items.append(item)
    return items, position


def _read_struct(data: bytes, position: int) -> tuple[dict[int, object], int]:
    fields: dict[int, object] = {}
    field_id = 0
    while data[position] != 0:
        delta, wire_type = data[position] >> 4, data[position] & 0x0F
        position += 1
        if delta:
            field_id += delta
        else:
            raw, position = read_varint(data, position)
            field_id = raw >> 1 ^ -(raw & 1)
        if wire_type in (1, 2):  # a boolean field lives in its header
            fields[field_id] = wire_type == 1
        else:
            fields[field_id], position = _read_value(data, position, wire_type)
    return fields, position + 1


def _int(value: int, wire_type: int = I32) -> tuple[int, bytes]:
    return wire_type, write_varint(value << 1 if value >= 0 else (-value << 1) - 1)


def _text(value: str) -> tuple[int, bytes]:
    raw = value.encode()
    return BINARY, write_varint(len(raw)) + raw


def _list(items: Sequence[tuple[int, bytes]]) -> tuple[int, bytes]:
    size = len(items)
    head = bytes([size << 4 | items[0][0]]) if size < 15 else bytes([0xF0 | items[0][0]]) + write_varint(size)
    return LIST_TYPE, head + b"".join(body for _, body in items)


def _struct(fields: dict[int, tuple[int, bytes] | None]) -> tuple[int, bytes]:
    out, previous = bytearray(), 0
    for field_id, field in fields.items():
        if field is None:
            continue
        out.append(field_id - previous << 4 | field[0])
        out += field[1]
        previous = field_id
    return STRUCT, bytes(out) + b"\x00"


# ---------------------------------------------------------------- reading


def read_pages(file: bytes, column: int, row_group: int = 0) -> list[Page]:
    """The pages of one leaf column (counted from 0) of one row group. ValueError when the column is compressed."""
    if file[:4] != MAGIC or file[-4:] != MAGIC:
        raise ValueError("not a Parquet file")
    footer_length = struct.unpack("<I", file[-8:-4])[0]
    footer, _ = _read_struct(file, len(file) - 8 - footer_length)
    meta = footer[4][row_group][1][column][3]  # type: ignore[index]
    if meta[4] != 0:
        raise ValueError("write the file with compression='none'")
    position = meta.get(11) or meta[9]
    end = position + meta[7]
    pages = []
    while position < end:
        header, position = _read_struct(file, position)
        raw = file[position : position + header[3]]  # type: ignore[operator]
        position += len(raw)
        pages.append(_to_page(header, raw))
    return pages


def _to_page(header: dict[int, object], raw: bytes) -> Page:
    if header[1] == DICTIONARY_PAGE:
        info: dict[int, int] = header[7]  # type: ignore[assignment]
        return Page("dictionary", info[1], info[2], b"", b"", raw)
    if header[1] == DATA_PAGE:
        info = header[5]  # type: ignore[assignment]
        return Page("data", info[1], info[2], b"", b"", raw)
    info = header[8]  # type: ignore[assignment]
    definition_end = info[6] + info[5]
    return Page("data_v2", info[1], info[4], raw[: info[6]], raw[info[6] : definition_end], raw[definition_end:])


# ---------------------------------------------------------------- writing


def _pages(column: EncodedColumn, num_rows: int) -> tuple[bytes, bytes]:
    dictionary = b""
    if column.dictionary is not None:
        size = _int(len(column.dictionary))
        info = _struct({1: _int(column.dictionary_size), 2: _int(PLAIN)})
        dictionary = _struct({1: _int(DICTIONARY_PAGE), 2: size, 3: size, 7: info})[1] + column.dictionary
    body = column.repetition_levels + column.definition_levels + column.data
    info = _struct(
        {
            1: _int(column.num_values),
            2: _int(column.num_nulls),
            3: _int(num_rows),
            4: _int(column.encoding),
            5: _int(len(column.definition_levels)),
            6: _int(len(column.repetition_levels)),
            7: (2, b""),  # is_compressed = false
        }
    )
    size = _int(len(body))
    return dictionary, _struct({1: _int(DATA_PAGE_V2), 2: size, 3: size, 8: info})[1] + body


def _schema(column: EncodedColumn) -> list[tuple[int, bytes]]:
    text = _int(UTF8) if column.physical_type == BYTE_ARRAY else None
    if not column.is_list:
        return [_struct({1: _int(column.physical_type), 3: _int(REQUIRED), 4: _text(column.name), 6: text})]
    return [
        _struct({3: _int(OPTIONAL), 4: _text(column.name), 5: _int(1), 6: _int(LIST)}),
        _struct({3: _int(REPEATED), 4: _text("list"), 5: _int(1)}),
        _struct({1: _int(column.physical_type), 3: _int(REQUIRED), 4: _text("element"), 6: text}),
    ]


def write_file(columns: Sequence[EncodedColumn], num_rows: int) -> bytes:
    """A complete Parquet file with one row group."""
    out = bytearray(MAGIC)
    chunks, schema = [], [_struct({4: _text("schema"), 5: _int(len(columns))})]
    for column in columns:
        start = len(out)
        dictionary, data = _pages(column, num_rows)
        out += dictionary + data
        size = _int(len(out) - start, I64)
        path = [_text(name) for name in ([column.name, "list", "element"] if column.is_list else [column.name])]
        meta = _struct(
            {
                1: _int(column.physical_type),
                2: _list([_int(column.encoding), _int(RLE), _int(PLAIN)]),
                3: _list(path),
                4: _int(0),
                5: _int(column.num_values, I64),
                6: size,
                7: size,
                9: _int(start + len(dictionary), I64),
                11: _int(start, I64) if dictionary else None,
            }
        )
        chunks.append(_struct({2: _int(start, I64), 3: meta}))
        schema += _schema(column)
    row_group = _struct({1: _list(chunks), 2: _int(len(out) - 4, I64), 3: _int(num_rows, I64)})
    footer = _struct(
        {1: _int(2), 2: _list(schema), 3: _int(num_rows, I64), 4: _list([row_group]), 6: _text(CREATED_BY)}
    )[1]
    return bytes(out) + footer + struct.pack("<I", len(footer)) + MAGIC
