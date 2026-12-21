import math
import os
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
    for number, line in enumerate(sys.stdin, start=1):  # one line at a time, as it arrives
        if not line.strip():
            continue
        result = parse(line)
        if result is None:
            skipped += 1
            print(f"line {number}: skipped {line.strip()!r}", file=sys.stderr)
            continue
        parsed += 1
        print(f"{result[0]}\t{result[1]}", flush=True)  # results reach a pipe right away
    print(f"parsed {parsed} lines, skipped {skipped}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        # The reader left (`| head`). Point stdout at /dev/null so the flush at exit cannot fail again.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        sys.exit(1)
