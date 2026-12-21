"""The example from the lesson: the newest B conflicts with A, so the resolver must backtrack."""

from resolver import ResolutionError, matches, parse_version, resolve

print(parse_version("1.10.0"), parse_version("2.0") == parse_version("2.0.0"))
for version, spec in [("2.9", "~=2.2"), ("3.0", "~=2.2"), ("1.4.9", "~=1.4.5"), ("2.1", ">=1.26, <3, !=2.0")]:
    print(f"{version!r} in {spec!r}: {matches(version, spec)}")

INDEX = {
    "A": {"2.0": {"C": "<2"}, "1.0": {}},
    "B": {"2.0": {"C": ">=2"}, "1.0": {"C": ">=1"}},
    "C": {"2.1": {}, "1.5": {}, "1.0": {}},
}
print(resolve({"A": ">=2", "B": ""}, INDEX))  # expected {'A': '2.0', 'B': '1.0', 'C': '1.5'}
try:
    resolve({"A": ">=2", "B": ">=2"}, INDEX)
except ResolutionError as error:
    print("conflict:", error)
