import io
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from columnar import (
    ELEMENT,
    EMPTY_LIST,
    NULL_LIST,
    Levels,
    ListArray,
    Predicate,
    Statistics,
    bit_pack,
    bit_unpack,
    compute_statistics,
    decode_strings,
    dictionary_encode,
    encode_strings,
    get_row,
    hybrid_decode,
    hybrid_encode,
    levels_to_list,
    list_array,
    list_to_levels,
    lists_column,
    may_match,
    prune,
    slice_rows,
    strings_column,
)
from parquet_file import read_pages, write_file, write_varint

# Rows and page bytes of the lesson; pyarrow 27 writes the same bytes.
LANGUAGES = ["vi", "en", "vi", "vi", "code", "en", "vi", "vi"] + ["vi"] * 12 + ["en"] * 2
ROWS = [[5, 7], None, [], [7, 7, 9]]
TOKEN_LISTS = pa.list_(pa.field("element", pa.int32(), nullable=False))


def ints(*values):
    return np.array(values, dtype=np.int64)


def parquet_bytes(table, **options):
    sink = io.BytesIO()
    pq.write_table(table, sink, compression="none", **options)
    return sink.getvalue()


def required_strings(values):
    return pa.table({"s": values}, schema=pa.schema([pa.field("s", pa.string(), nullable=False)]))


def random_runs(rng, size, distinct):
    lengths = rng.choice([1, 1, 2, 3, 7, 8, 9, 20], size)
    return np.repeat(rng.integers(0, distinct, size), lengths)[:size]


def random_rows(rng, count):
    return [None if rng.random() < 0.2 else rng.integers(0, 50_000, rng.integers(0, 5)).tolist() for _ in range(count)]


def rows_of(array):
    rows = [get_row(array, i) for i in range(array.length)]
    return [None if row is None else row.tolist() for row in rows]


# ---------------------------------------------------------------- bit_pack and bit_unpack
def test_bit_pack_matches_the_example_of_the_specification():
    assert bit_pack(np.arange(8), 3) == bytes([0b10001000, 0b11000110, 0b11111010])


def test_bit_pack_fills_the_last_byte_with_zeros():
    assert bit_pack(ints(1, 1, 1), 3) == bytes([0b01001001, 0b00000000])
    assert bit_pack(ints(5), 9) == bytes([5, 0])


@pytest.mark.parametrize("width", [1, 2, 5, 8, 13, 17, 31, 32])
def test_bit_pack_agrees_with_arithmetic_on_one_big_integer(width):
    values = np.random.default_rng(width).integers(0, 1 << width, 101)
    values[0], values[-1] = (1 << width) - 1, (1 << width) - 1
    number = sum(int(v) << i * width for i, v in enumerate(values))
    packed = bit_pack(values, width)
    assert packed == number.to_bytes((101 * width + 7) // 8, "little")
    np.testing.assert_array_equal(bit_unpack(packed, width, 101), values)


def test_bit_pack_width_zero_and_no_values():
    assert bit_pack(ints(0, 0, 0), 0) == b"" and bit_pack(ints(), 7) == b""
    np.testing.assert_array_equal(bit_unpack(b"", 0, 3), [0, 0, 0])
    assert len(bit_unpack(b"", 7, 0)) == 0


@pytest.mark.parametrize(("values", "width"), [([4], 2), ([-1], 4), ([1], 0), ([0], 33), ([0], -1)])
def test_bit_pack_rejects_values_that_do_not_fit(values, width):
    with pytest.raises(ValueError):
        bit_pack(np.array(values), width)


def test_bit_unpack_ignores_what_follows_the_values():
    np.testing.assert_array_equal(bit_unpack(bytes([0b11111001, 0xFF]), 3, 2), [1, 7])


def test_bit_unpack_rejects_short_data_and_a_negative_count():
    for data, width, count in [(b"\x01", 3, 3), (b"", 1, 1), (b"\x01", 1, -1), (b"\x01" * 9, 33, 1)]:
        with pytest.raises(ValueError):
            bit_unpack(data, width, count)


# ---------------------------------------------------------------- hybrid_encode
def test_hybrid_encode_the_page_of_the_lesson():
    indices = ints(0, 1, 0, 0, 2, 1, 0, 0, *[0] * 12, 1, 1)
    assert hybrid_encode(indices, 2) == bytes.fromhex("03 04 06 18 00 04 01")


def test_hybrid_encode_switches_to_rle_at_eight_equal_values():
    assert hybrid_encode(ints(*[1] * 8, 0, 1), 1) == bytes([16, 1, 3, 0b10])
    assert hybrid_encode(ints(*[1] * 7, 0, 1), 1) == bytes([5, 0b01111111, 0b1])


def test_hybrid_encode_takes_a_short_last_run_as_rle_only_when_no_group_is_open():
    assert hybrid_encode(ints(3, 3, 3), 2) == bytes([6, 3])
    assert hybrid_encode(ints(0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1), 1) == bytes([5, 0b10101010, 0b111])


def test_hybrid_encode_counts_a_run_from_the_current_position():
    assert hybrid_encode(ints(0, *[1] * 10), 1) == bytes([5, 0b11111110, 0b111])


def test_hybrid_encode_writes_neighbouring_groups_as_one_run():
    values = np.arange(24) % 3
    assert hybrid_encode(values, 2) == bytes([7]) + bit_pack(values, 2)


def test_hybrid_encode_long_runs_and_wide_values():
    assert hybrid_encode(np.full(1000, 300), 9) == write_varint(2000) + bytes([44, 1])
    assert hybrid_encode(np.zeros(9, dtype=np.int64), 0) == bytes([18])
    assert hybrid_encode(ints(), 3) == b""


def test_hybrid_encode_rejects_values_that_do_not_fit():
    for values in ([0, 4], [4] * 8, [-1] * 8):  # in a bit-packed group, and as the value of an RLE run
        with pytest.raises(ValueError):
            hybrid_encode(ints(*values), 2)


def test_hybrid_round_trip_on_random_runs():
    rng = np.random.default_rng(1)
    for size in range(1, 200, 3):
        width = int(rng.integers(1, 12))
        values = random_runs(rng, size, 1 << width)
        np.testing.assert_array_equal(hybrid_decode(hybrid_encode(values, width), width, size), values)


# ---------------------------------------------------------------- hybrid_decode
def test_hybrid_decode_accepts_any_cut_into_runs():
    pieces = bytes([2, 1]) + bytes([3, 0b00000101]) + bytes([4, 0]) + bytes([3, 0b11])
    np.testing.assert_array_equal(hybrid_decode(pieces, 1, 13), [1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1])


def test_hybrid_decode_at_the_smallest_and_the_largest_width():
    np.testing.assert_array_equal(hybrid_decode(bytes([6, 3]), 0, 11), [0] * 11)
    top = (1 << 32) - 1
    np.testing.assert_array_equal(hybrid_decode(b"\x04" + b"\xff" * 4 + b"\x03" + b"\xff" * 32, 32, 10), [top] * 10)


def test_hybrid_decode_ignores_padding_and_later_bytes():
    np.testing.assert_array_equal(hybrid_decode(bytes([3, 0b11111101, 0xFF]), 1, 3), [1, 0, 1])
    np.testing.assert_array_equal(hybrid_decode(bytes([200, 1, 5]), 3, 2), [5, 5])
    assert len(hybrid_decode(b"\x03", 1, 0)) == 0


@pytest.mark.parametrize(
    ("data", "width", "count"),
    [
        (b"", 1, 1),
        (bytes([0, 1, 4, 1]), 1, 2),  # RLE run of length 0
        (bytes([1, 4, 1]), 1, 2),  # bit-packed run without groups
        (bytes([4]), 1, 2),  # no value after the header
        (bytes([5, 0xFF]), 1, 8),  # two groups promised, one there
        (bytes([4, 1]), 1, 3),  # two values, three wanted
        (bytes([0x80]), 1, 1),  # half a varint
        (bytes([4, 4]), 2, 2),  # 4 does not fit in two bits
        (bytes([4, 1]), 1, -1),
        (bytes([4, 1]), 33, 1),
        (b"", 33, 0),
    ],
)
def test_hybrid_decode_rejects_damaged_data(data, width, count):
    with pytest.raises(ValueError):
        hybrid_decode(data, width, count)


# ---------------------------------------------------------------- strings
def test_dictionary_encode_keeps_the_order_of_first_appearance():
    dictionary, indices = dictionary_encode(LANGUAGES)
    assert tuple(dictionary) == ("vi", "en", "code")
    np.testing.assert_array_equal(indices, [0, 1, 0, 0, 2, 1, 0, 0, *[0] * 12, 1, 1])
    assert len(dictionary_encode([])[1]) == 0


def test_encode_strings_writes_the_bytes_of_pyarrow():
    dictionary, data, size = encode_strings(LANGUAGES)
    assert dictionary == b"\x02\0\0\0vi\x02\0\0\0en\x04\0\0\0code"
    assert data == bytes.fromhex("02 03 04 06 18 00 04 01")
    assert size == 3
    assert encode_strings(["vi"] * 9) == (b"\x02\0\0\0vi", bytes.fromhex("01 12 00"), 1)


def test_encode_strings_counts_utf8_bytes():
    dictionary, _, _ = encode_strings(["tiếng", ""])
    assert dictionary == b"\x07\0\0\0" + "tiếng".encode() + b"\0\0\0\0"


def test_strings_longer_than_255_bytes():
    values = ["é" * 200, "b"]
    dictionary, data, _ = encode_strings(values)
    assert dictionary[:4] == bytes([0x90, 1, 0, 0]) and decode_strings(dictionary, data, 2) == values


def test_a_string_column_without_values():
    assert encode_strings([]) == (b"", b"\x00", 0)
    assert decode_strings(b"", b"\x00", 0) == []


@pytest.mark.parametrize("version", ["1.0", "2.0"])
def test_decode_strings_reads_pages_written_by_pyarrow(version):
    rng = np.random.default_rng(2)
    for distinct in (1, 2, 3, 40, 700):
        values = [f"giá trị {v}" for v in random_runs(rng, 3000, distinct)]
        file = parquet_bytes(required_strings(values), data_page_version=version)
        dictionary, page = read_pages(file, 0)
        assert decode_strings(dictionary.body, page.body, page.num_values) == values


def test_decode_strings_takes_the_width_from_the_page():
    page = bytes([5, 3]) + bit_pack(np.arange(8) % 2, 5)
    assert decode_strings(b"\x01\0\0\0a\x01\0\0\0b", page, 3) == ["a", "b", "a"]


def test_decode_strings_rejects_damaged_pages():
    dictionary, data, _ = encode_strings(LANGUAGES)
    for bad_dictionary, bad_data in [
        (dictionary[:-1], data),
        (dictionary + b"\x01", data),
        (dictionary, data[:-1]),
        (dictionary, b""),
        (dictionary[:6], data),  # only "vi" is left, index 2 points outside
        (dictionary[:6], bytes([1, 44, 1])),  # index 1 is the first one outside
    ]:
        with pytest.raises(ValueError):
            decode_strings(bad_dictionary, bad_data, len(LANGUAGES))


# ---------------------------------------------------------------- lists in memory
def test_list_array_has_the_buffers_of_arrow():
    array, arrow = list_array(ROWS), pa.array(ROWS, TOKEN_LISTS)
    validity, offsets, _, values = arrow.buffers()
    np.testing.assert_array_equal(array.offsets, np.frombuffer(offsets, np.int32)[:5])
    np.testing.assert_array_equal(array.values, np.frombuffer(values, np.int32)[:5])
    assert array.validity == validity.to_pybytes()[:1] == bytes([0b1101])
    assert (array.length, array.offset) == (4, 0)
    assert array.offsets.dtype == np.int32 and array.values.dtype == np.int32


def test_list_array_without_nulls_and_without_rows():
    assert list_array([[1], []]).validity is None
    empty = list_array([])
    assert empty.length == 0 and empty.offsets.tolist() == [0] and len(empty.values) == 0


def test_get_row_finds_rows_beyond_the_first_validity_byte():
    rows = [None if i % 3 == 0 else [i] * (i % 4) for i in range(21)]
    assert rows_of(list_array(rows)) == rows


def test_get_row_rejects_a_row_outside_the_array():
    part = slice_rows(list_array(ROWS), 1, 3)
    for i in (-1, 2):
        with pytest.raises(IndexError):
            get_row(part, i)


def test_slices_share_every_buffer():
    array = list_array(ROWS)
    part = slice_rows(slice_rows(array, 1, 4), 1, 3)
    assert part.values is array.values and part.offsets is array.offsets and part.validity is array.validity
    assert (part.offset, part.length) == (2, 2)
    assert rows_of(part) == [[], [7, 7, 9]]
    assert np.shares_memory(get_row(part, 1), array.values)
    assert rows_of(slice_rows(part, 2, 2)) == []


def test_slice_rows_rejects_a_range_outside_the_array():
    part = slice_rows(list_array(ROWS), 1, 3)  # the row after it exists, but not in part
    for start, stop in [(-1, 1), (0, 3), (2, 1)]:
        with pytest.raises(ValueError):
            slice_rows(part, start, stop)


# ---------------------------------------------------------------- levels
def test_list_to_levels_the_example_of_the_lesson():
    levels = list_to_levels(list_array(ROWS))
    assert levels.repetition.tolist() == [0, 1, 0, 0, 0, 1, 1]
    assert levels.definition.tolist() == [2, 2, 0, 1, 2, 2, 2]
    assert levels.values.tolist() == [5, 7, 7, 7, 9]


def test_list_to_levels_agrees_with_the_pages_of_pyarrow():
    rows = random_rows(np.random.default_rng(3), 2000)
    file = parquet_bytes(pa.table({"t": pa.array(rows, TOKEN_LISTS)}), use_dictionary=False, data_page_version="2.0")
    levels, start, taken = list_to_levels(list_array(rows)), 0, 0
    for page in read_pages(file, 0):
        stop = start + page.num_values
        definition = hybrid_decode(page.definition_levels, 2, page.num_values)
        np.testing.assert_array_equal(levels.definition[start:stop], definition)
        np.testing.assert_array_equal(
            levels.repetition[start:stop], hybrid_decode(page.repetition_levels, 1, page.num_values)
        )
        values = np.frombuffer(page.body, "<i4")
        np.testing.assert_array_equal(levels.values[taken : taken + len(values)], values)
        start, taken = stop, taken + len(values)
    assert start == len(levels.definition) and taken == len(levels.values)


def test_list_to_levels_of_a_slice_leaves_out_the_other_rows():
    rows = random_rows(np.random.default_rng(4), 40)
    part, whole = list_to_levels(slice_rows(list_array(rows), 9, 31)), list_to_levels(list_array(rows[9:31]))
    for name in ("repetition", "definition", "values"):
        np.testing.assert_array_equal(getattr(part, name), getattr(whole, name))


def test_list_to_levels_skips_the_bytes_reserved_for_a_null_row():
    array = ListArray(np.array([0, 2, 3], np.int32), np.array([8, 8, 9], np.int32), bytes([0b10]), 2)
    levels = list_to_levels(array)
    assert levels.definition.tolist() == [NULL_LIST, ELEMENT] and levels.values.tolist() == [9]


def test_levels_to_list_inverts_list_to_levels():
    rng = np.random.default_rng(5)
    for count in (0, 1, 7, 8, 9, 200):
        rows = random_rows(rng, count)
        expected, got = list_array(rows), levels_to_list(list_to_levels(list_array(rows)))
        np.testing.assert_array_equal(got.offsets, expected.offsets)
        np.testing.assert_array_equal(got.values, expected.values)
        assert got.offsets.dtype == np.int32
        assert (got.validity, got.length, got.offset) == (expected.validity, expected.length, 0)


@pytest.mark.parametrize(
    ("repetition", "definition", "values"),
    [
        ([0, 0], [ELEMENT], [1]),
        ([1], [ELEMENT], [1]),
        ([0, 1], [ELEMENT, EMPTY_LIST], [1]),
        ([0, 1], [NULL_LIST, ELEMENT], [1]),
        ([0, 0], [ELEMENT, ELEMENT], [1]),
        ([0, 0], [ELEMENT, NULL_LIST], [1, 2]),
        ([0], [ELEMENT, ELEMENT], [1, 2]),
        ([0, 1], [EMPTY_LIST, ELEMENT], [1]),
        ([0, 1], [ELEMENT, NULL_LIST], [1]),
        ([0, 1, 0, 1], [ELEMENT, ELEMENT, NULL_LIST, ELEMENT], [1, 2, 3]),
        ([0, 0], [3, ELEMENT], [9]),  # the levels of a list whose elements may be null
        ([0], [-1], []),
        ([0, 2], [ELEMENT, ELEMENT], [1, 2]),
        ([0, -1], [ELEMENT, ELEMENT], [1, 2]),
    ],
)
def test_levels_to_list_rejects_levels_that_describe_no_list(repetition, definition, values):
    with pytest.raises(ValueError):
        levels_to_list(Levels(ints(*repetition), ints(*definition), np.array(values, dtype=np.int32)))


# ---------------------------------------------------------------- statistics
def test_compute_statistics_leaves_out_nulls_and_nan():
    values = np.array([3.0, math.nan, -99.0, 1.5])
    stats = compute_statistics(values, np.array([True, True, False, True]))
    assert stats == Statistics(4, 1, 1.5, 3.0)


def test_compute_statistics_without_a_comparable_value():
    nothing = compute_statistics(np.array([math.nan, 1.0]), np.array([True, False]))
    assert nothing == Statistics(2, 1, None, None)
    assert compute_statistics(np.array([], dtype=np.int64), np.array([], dtype=bool)) == Statistics(0, 0, None, None)


def test_compute_statistics_does_not_round_large_integers():
    values = np.array([2**62 + 1, -(2**62) - 1])
    stats = compute_statistics(values, np.array([True, True]))
    assert (stats.minimum, stats.maximum) == (-(2**62) - 1, 2**62 + 1)
    assert type(stats.maximum) is int


def test_compute_statistics_keeps_infinities():
    stats = compute_statistics(np.array([1.0, math.inf, -math.inf]), np.array([True] * 3))
    assert (stats.minimum, stats.maximum) == (-math.inf, math.inf)


def test_compute_statistics_rejects_other_shapes():
    for values, valid in [(np.zeros(2), np.ones(3, bool)), (np.zeros((2, 2)), np.ones((2, 2), bool))]:
        with pytest.raises(ValueError):
            compute_statistics(values, valid)


def test_compute_statistics_agrees_with_the_footer_of_pyarrow():
    rng = np.random.default_rng(6)
    values, valid = rng.integers(-1000, 1000, 500), rng.random(500) > 0.3
    table = pa.table({"x": pa.array(values, mask=~valid)})
    metadata = pq.read_metadata(io.BytesIO(parquet_bytes(table, row_group_size=100)))
    for g in range(5):
        footer = metadata.row_group(g).column(0).statistics
        part = slice(100 * g, 100 * g + 100)
        assert compute_statistics(values[part], valid[part]) == Statistics(
            100, footer.null_count, footer.min, footer.max
        )


# ---------------------------------------------------------------- pruning
@pytest.mark.parametrize(
    ("operator", "keeps"),
    [
        ("==", [False, True, True, True, False]),
        ("<", [False, False, True, True, True]),
        ("<=", [False, True, True, True, True]),
        (">", [True, True, True, False, False]),
        (">=", [True, True, True, True, False]),
        ("!=", [True, True, True, True, True]),
    ],
)
def test_may_match_at_and_around_the_bounds(operator, keeps):
    stats = Statistics(10, 0, 20, 30)
    assert [may_match(stats, Predicate("x", operator, v)) for v in (19, 20, 25, 30, 31)] == keeps


def test_may_match_not_equal_can_skip_only_a_constant_integer_column():
    assert not may_match(Statistics(5, 0, 7, 7), Predicate("x", "!=", 7))
    assert not may_match(Statistics(5, 2, 7, 7), Predicate("x", "!=", 7))
    assert not may_match(Statistics(5, None, 7, 7), Predicate("x", "!=", 7))
    assert may_match(Statistics(5, 0, 7, 7), Predicate("x", "!=", 8))
    assert may_match(Statistics(5, 0, 1.0, 1.0), Predicate("x", "!=", 1.0))  # NaN may hide behind these bounds


def test_may_match_takes_zero_for_a_bound():
    assert not may_match(Statistics(5, 0, 0, 9), Predicate("x", "<", 0))
    assert not may_match(Statistics(5, 0, -9.0, 0.0), Predicate("x", ">", 0))


def test_may_match_compares_large_integers_exactly():
    big = 2**53
    assert may_match(Statistics(1, 0, big + 1, big + 1), Predicate("x", ">", big))
    assert may_match(Statistics(2, 0, big, big), Predicate("x", "!=", big + 1))


def test_may_match_nulls():
    is_null = Predicate("x", "is_null")
    assert not may_match(Statistics(5, 0, 1, 2), is_null)
    assert may_match(Statistics(5, 1, 1, 2), is_null)
    assert may_match(Statistics(5, None, 1, 2), is_null)
    all_null = Statistics(5, 5, None, None)
    assert may_match(all_null, is_null)
    assert not any(may_match(all_null, Predicate("x", operator, 1)) for operator in ("==", "!=", "<", "<=", ">", ">="))


@pytest.mark.parametrize("absent", [None, math.nan])
def test_may_match_uses_the_bound_that_is_there(absent):
    only_max = Statistics(5, 0, absent, 9)
    assert not may_match(only_max, Predicate("x", ">", 9)) and may_match(only_max, Predicate("x", "<", -100))
    only_min = Statistics(5, None, 3, absent)
    assert not may_match(only_min, Predicate("x", "==", 2)) and may_match(only_min, Predicate("x", ">=", 100))
    neither = Statistics(5, None, absent, absent)
    assert all(may_match(neither, Predicate("x", op, 1)) for op in ("==", "!=", "<", "<=", ">", ">=", "is_null"))


def matching(values, valid, predicate):
    if predicate.operator == "is_null":
        return ~valid
    compare = {"==": np.equal, "!=": np.not_equal, "<": np.less, "<=": np.less_equal, ">": np.greater}
    return compare.get(predicate.operator, np.greater_equal)(values, predicate.value) & valid


def test_prune_never_drops_a_matching_row():
    rng = np.random.default_rng(7)
    operators = ["==", "!=", "<", "<=", ">", ">=", "is_null"]
    skipped = 0
    for _ in range(400):
        columns, groups = {}, []
        for name in ("a", "b"):
            values = np.sort(rng.integers(0, 6, 24)).astype(float if rng.random() < 0.5 else np.int64)
            if values.dtype == float:
                values[rng.random(24) < 0.2] = math.nan
            columns[name] = (values, rng.random(24) > rng.choice([0.0, 0.3, 0.9]))
        for g in range(6):
            part = slice(4 * g, 4 * g + 4)
            groups.append({name: compute_statistics(v[part], ok[part]) for name, (v, ok) in columns.items()})
        predicates = [Predicate(n, operators[rng.integers(7)], int(rng.integers(-1, 7))) for n in ("a", "b")]
        kept = prune(groups, predicates)
        rows = np.logical_and.reduce([matching(*columns[p.column], p) for p in predicates])
        assert set(np.flatnonzero(rows) // 4) <= set(kept), (predicates, groups)
        skipped += 6 - len(kept)
    assert skipped > 400


def test_prune_needs_all_predicates_and_keeps_what_it_does_not_know():
    groups = [{"t": Statistics(9, 0, 10 * g, 10 * g + 9), "n": Statistics(9, 0, g, g)} for g in range(4)]
    groups.append({"n": Statistics(9, 0, 2, 2)})
    assert list(prune(groups, [Predicate("t", ">=", 15), Predicate("t", "<", 30)])) == [1, 2, 4]
    assert list(prune(groups, [Predicate("t", ">=", 15), Predicate("n", "==", 2)])) == [2, 4]
    assert list(prune(groups, [])) == [0, 1, 2, 3, 4]


# ---------------------------------------------------------------- whole files
def test_pyarrow_reads_a_file_made_of_these_encodings():
    rng = np.random.default_rng(8)
    languages = [f"ngôn ngữ {v}" for v in random_runs(rng, 1500, 9)]
    rows = random_rows(rng, 1500)
    tokens = slice_rows(list_array([[1], None, *rows, [2, 3]]), 2, 1502)
    file = write_file([strings_column("lang", languages), lists_column("tokens", tokens)], 1500)
    table = pq.read_table(io.BytesIO(file))
    assert table["lang"].to_pylist() == languages
    assert table["tokens"].to_pylist() == rows


def test_inputs_are_not_modified():
    values, valid = np.array([1.0, math.nan, 3.0]), np.array([True, True, False])
    indices, rows = np.arange(20) % 3, [[1, 2], None, []]
    levels = list_to_levels(list_array(rows))
    copies = [a.copy() for a in (values, valid, indices, levels.repetition, levels.definition, levels.values)]
    compute_statistics(values, valid)
    hybrid_encode(indices, 2)
    bit_pack(indices, 2)
    levels_to_list(levels)
    for a, b in zip((values, valid, indices, levels.repetition, levels.definition, levels.values), copies, strict=True):
        np.testing.assert_array_equal(a, b)
    assert rows == [[1, 2], None, []]
