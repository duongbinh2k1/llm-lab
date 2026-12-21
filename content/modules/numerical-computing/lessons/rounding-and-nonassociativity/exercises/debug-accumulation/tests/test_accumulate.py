import ast
import math
from pathlib import Path

import accumulate
import numpy as np
import pytest
from accumulate import total

# Ways to get the sum computed by something other than float32 additions in the learner's own loop.
FORBIDDEN = {
    "float64",
    "double",
    "longdouble",
    "float128",
    "fsum",
    "sum",
    "nansum",
    "cumsum",
    "reduce",
    "astype",
    "einsum",
    "dot",
}


def exact_sum(values):
    return math.fsum(values.astype(np.float64))


def relative_error(got, exact):
    return abs(float(got) - exact) / abs(exact)


def test_a_million_small_values():
    values = np.full(1_000_000, 0.1, dtype=np.float32)
    got = total(values)
    err = relative_error(got, exact_sum(values))
    assert err < 1e-6, f"sum of 1e6 × 0.1 is {got!r}, relative error {err:.2e} (must be below 1e-06)"


def test_random_values_of_mixed_scale():
    values = (np.random.default_rng(0).lognormal(sigma=3.0, size=200_000)).astype(np.float32)
    got = total(values)
    err = relative_error(got, exact_sum(values))
    assert err < 1e-6, f"relative error {err:.2e} on 2e5 values spanning many magnitudes (must be below 1e-06)"


def test_small_values_are_not_swallowed_by_a_large_one():
    values = np.array([2.0**24] + [1.0] * 1000, dtype=np.float32)
    got = total(values)
    err = relative_error(got, 2.0**24 + 1000)
    assert err < 1e-6, (
        f"2^24 followed by 1000 ones sums to 16778216; got {got!r} (relative error {err:.2e}): the ones were lost"
    )


def test_result_stays_float32():
    got = total(np.full(10, 0.1, dtype=np.float32))
    assert isinstance(got, np.float32), f"accumulate in float32 and return np.float32, got {type(got).__name__}"


def test_empty_array_sums_to_zero():
    got = total(np.array([], dtype=np.float32))
    assert got == 0 and isinstance(got, np.float32), f"an empty array sums to np.float32(0), got {got!r}"


def test_input_is_not_modified():
    values = np.array([1.5, 2.5, 3.5], dtype=np.float32)
    total(values)
    assert values.tolist() == [1.5, 2.5, 3.5], f"the input array was modified: {values.tolist()}"


@pytest.mark.parametrize("values", [[1.0, -1.0], [3.0, 4.0, -7.0], [0.5] * 8])
def test_exact_small_cases(values):
    array = np.array(values, dtype=np.float32)
    assert total(array) == np.float32(math.fsum(values)), f"total({values}) should be {math.fsum(values)}"


def test_accumulates_in_its_own_float32_loop():
    # Only `total` is inspected: the `__main__` demo may use fsum to show the exact answer.
    module = ast.parse(Path(accumulate.__file__).read_text(encoding="utf-8"))
    tree = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "total")
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    used = sorted(names & FORBIDDEN)
    assert not used, f"keep every addition in float32 and in your own loop; accumulate.py uses {used}"
