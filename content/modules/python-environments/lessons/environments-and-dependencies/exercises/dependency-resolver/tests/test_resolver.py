from __future__ import annotations

import ast
import itertools
import random
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from resolver import ResolutionError, matches, parse_version, resolve

SOURCE = Path(__file__).resolve().parents[1] / "resolver.py"


def test_parse_version():
    assert parse_version("1.10.0") == (1, 10)
    assert parse_version("0") == (0,)
    assert parse_version("2.0.0") == parse_version("2") == (2,)
    assert parse_version("1.9") < parse_version("1.10")
    for bad in ["", "1.", ".1", "1..2", "1.2rc1", "v1", "1.2+cu124", "a", " 1.0", "1.0 ", "١.٢"]:
        with pytest.raises(ValueError):
            parse_version(bad)


@pytest.mark.parametrize(
    ("version", "specifier", "expected"),
    [
        ("2.1", "==2.1.0", True),
        ("2.1.1", "==2.1", False),
        ("2.9.3", "==2.*", True),
        ("3.0", "==2.*", False),
        ("1", "==1.0.*", True),
        ("2.1", "!=2.1.0", False),
        ("1.26.4", ">=1.26,<2", True),
        ("2.0.0", ">=1.26,<2", False),
        ("2.9", "~=2.2", True),
        ("2.1", "~=2.2", False),
        ("3.0", "~=2.2", False),
        ("1.4.9", "~=1.4.5", True),
        ("1.5", "~=1.4.5", False),
        ("2.1", "~=2.0.0", False),
        ("5", "", True),
        ("2.1", " >= 1.26 , < 3 , != 2.0 ", True),
        ("2.0", ">=1.26, <3, !=2.0", False),
        ("3.1", "!=3.*", False),
    ],
)
def test_matches_examples(version, specifier, expected):
    assert matches(version, specifier) is expected


@pytest.mark.parametrize("bad", ["=>1.0", "~=2", ">=2.*", "==", "1.0", "==1.0rc1", ">=1.0;", "<1.*", "<0.5, =>1"])
def test_matches_rejects_bad_clauses(bad):
    with pytest.raises(ValueError):
        matches("1.0", bad)


def _random_version(rng: random.Random) -> str:
    return ".".join(str(rng.randint(0, 3)) for _ in range(rng.randint(1, 3)))


def _random_clause(rng: random.Random) -> str:
    operator = rng.choice(["==", "!=", "<", "<=", ">", ">=", "~=", "==*", "!=*"])
    if operator in ("==*", "!=*"):
        return f"{operator[:2]}{_random_version(rng)}.*"
    target = _random_version(rng)
    if operator == "~=" and "." not in target:
        target += f".{rng.randint(0, 3)}"
    return operator + target


def test_matches_agrees_with_packaging():
    rng = random.Random(440)
    for _ in range(4000):
        specifier = ",".join(_random_clause(rng) for _ in range(rng.randint(1, 3)))
        version = _random_version(rng)
        expected = Version(version) in SpecifierSet(specifier, prereleases=True)
        assert matches(version, specifier) is expected, f"{version} vs {specifier!r}"


LESSON_INDEX = {
    "A": {"2.0": {"C": "<2"}, "1.0": {}},
    "B": {"2.0": {"C": ">=2"}, "1.0": {"C": ">=1"}},
    "C": {"2.1": {}, "1.5": {}, "1.0": {}},
}


def test_newest_when_there_is_no_conflict():
    index = {"A": {"1.0": {"C": ""}, "1.10": {"C": ">=1"}, "1.9": {}}, "C": {"1.2": {}, "0.9": {}}}
    assert resolve({"A": ""}, index) == {"A": "1.10", "C": "1.2"}


def test_backtracks_to_an_older_version():
    assert resolve({"A": ">=2", "B": ""}, LESSON_INDEX) == {"A": "2.0", "B": "1.0", "C": "1.5"}


def test_impossible():
    with pytest.raises(ResolutionError):
        resolve({"A": ">=2", "B": ">=2"}, LESSON_INDEX)
    with pytest.raises(ResolutionError):
        resolve({"C": ">=3"}, LESSON_INDEX)


def test_unknown_package():
    with pytest.raises(ResolutionError):
        resolve({"A": "", "D": ""}, LESSON_INDEX)
    with pytest.raises(ResolutionError):
        resolve({"X": ""}, {"X": {"1.0": {"missing": ">=1"}}})


def test_only_needed_packages_are_returned():
    index = {**LESSON_INDEX, "unused": {"1.0": {}}}
    assert resolve({"A": "<2"}, index) == {"A": "1.0"}


def test_unknown_package_that_is_never_needed_does_not_matter():
    index = {"X": {"2.0": {"broken": ""}, "1.0": {}}}
    with pytest.raises(ResolutionError):
        resolve({"X": ">=2"}, index)
    assert resolve({"X": "<2"}, index) == {"X": "1.0"}
    assert resolve({"X": ""}, index) == {"X": "1.0"}, "a version whose dependency is missing is skipped"


def test_deep_backtracking():
    # Only the oldest of 200 versions of `top` fits; every newer one needs a `base` that does not exist.
    index = {
        "top": {f"1.{i}": {"base": f">={i}"} for i in range(200)},
        "base": {"0.5": {}},
        "app": {"1.0": {"top": "", "base": "<1"}},
    }
    assert resolve({"app": ""}, index) == {"app": "1.0", "top": "1.0", "base": "0.5"}


def _closure_ok(requirements, index, chosen):
    for name, spec in requirements.items():
        if name not in chosen or not matches(chosen[name], spec):
            return False
    needed = set(requirements)
    for name, version in chosen.items():
        for dependency, spec in index[name][version].items():
            if dependency not in chosen or not matches(chosen[dependency], spec):
                return False
            needed.add(dependency)
    return needed == set(chosen)


def _brute_force_has_solution(requirements, index):
    names = sorted(index)
    for choice in itertools.product(*[[None, *index[name]] for name in names]):
        chosen = {name: version for name, version in zip(names, choice, strict=True) if version is not None}
        if _closure_ok(requirements, index, chosen):
            return True
    return False


def _random_index(rng: random.Random):
    names = ["a", "b", "c", "d"]
    index = {}
    for name in names:
        versions = rng.sample(["1.0", "1.5", "2.0", "2.5", "3.0"], rng.randint(1, 3))
        index[name] = {
            version: {
                dependency: rng.choice(["", ">=2", "<2", "~=2.0", "==1.*", "!=2.0", ">=1.5,<3"])
                for dependency in rng.sample([other for other in names if other != name], rng.randint(0, 2))
            }
            for version in versions
        }
        if rng.random() < 0.3:
            index[name]["9.0"] = {"ghost": ""}  # newest version needs a package the index does not have
    requirements = {name: rng.choice(["", ">=2", "<2.5"]) for name in rng.sample(names, rng.randint(1, 2))}
    return requirements, index


def test_random_indexes_against_brute_force():
    rng = random.Random(2020)
    solved = failed = 0
    for _ in range(300):
        requirements, index = _random_index(rng)
        exists = _brute_force_has_solution(requirements, index)
        if exists:
            chosen = resolve(requirements, index)
            assert _closure_ok(requirements, index, chosen), (requirements, index, chosen)
            solved += 1
        else:
            with pytest.raises(ResolutionError):
                resolve(requirements, index)
            failed += 1
    assert solved > 50 and failed > 20


def test_does_not_use_packaging():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    }
    imported |= {(node.module or "").split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not imported & {"packaging", "pip", "uv", "resolvelib"}
