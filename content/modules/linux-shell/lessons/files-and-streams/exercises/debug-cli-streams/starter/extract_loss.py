import math
import sys


def parse(line: str) -> tuple[str, str] | None:
    """(step, loss) of a log line, None if it has no step or no finite loss."""
    fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
    step, loss = fields.get("step"), fields.get("loss")
    if step is None or loss is None:
        return None
    try:
        if not math.isfinite(float(loss)):
            return None
    except ValueError:
        return None
    return step, loss


def main() -> int:
    parsed = skipped = 0
    for number, line in enumerate(sys.stdin.readlines(), start=1):
        if not line.strip():
            continue
        result = parse(line)
        if result is None:
            skipped += 1
            print(f"line {number}: skipped {line.strip()!r}")
            continue
        parsed += 1
        print(f"{result[0]}\t{result[1]}")
    print(f"parsed {parsed} lines, skipped {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
