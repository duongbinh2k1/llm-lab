"""A small experiment tracker: what a run is, a metric log that survives a crash, and the arithmetic of choosing among
runs. Scores are losses everywhere: lower is better. The clock and the training function are arguments."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
from numpy.typing import NDArray

# Settings that change where or how loudly a run works, not what it computes.
VOLATILE = frozenset({"run_name", "output_dir", "log_every"})


class TrainingFailed(Exception):
    """Raised by a training function whose run diverged or crashed for good."""


@dataclass(frozen=True)
class RunSpec:
    """Everything that decides the numbers of one run."""

    commit: str
    patch: str | None  # digest of the uncommitted changes, None for a clean tree
    config: Mapping[str, object]  # resolved: defaults included; a secret appears as its name, never as its value
    data: str  # hash of the snapshot of the data
    environment: str  # digest of the image or of the lock file
    seed: int


@dataclass(frozen=True)
class Record:
    """One line of the log. A start record has metrics None, and step is the checkpoint the attempt goes on from."""

    attempt: int
    step: int
    time_s: float
    metrics: Mapping[str, float] | None


@dataclass(frozen=True)
class RunResult:
    group: str  # same configuration, whatever the seed
    seed: int
    protocol: str  # digest of evaluation data and scoring code
    steps: int  # training budget
    loss: float | None  # None or not finite for a run that failed


@dataclass(frozen=True)
class GroupRow:
    group: str
    finished: int
    failed: int
    mean: float | None  # None when a seed failed
    sd: float | None  # between seeds, ddof 1; None when a seed failed or there is only one


@dataclass(frozen=True)
class NoiseEstimate:
    seed_sd: float  # sigma: between seeds of one configuration
    config_sd: float  # tau: between the true means of the configurations
    optimism: float  # how much the best single run flatters itself, on average


@dataclass(frozen=True)
class Confirmation:
    group: str
    search_loss: float  # the score that won; too good on average
    fresh_mean: float
    fresh_se: float


@dataclass(frozen=True)
class Rung:
    steps: int  # training steps of each run when it is scored
    losses: Mapping[Hashable, float | None]  # every run scored here, in order of entry; None for a failed run


@dataclass(frozen=True)
class HalvingResult:
    winner: Hashable
    loss: float
    rungs: tuple[Rung, ...]
    total_steps: int


# ---------------------------------------------------------------- identity
def _check_json(value: object) -> None:
    """Provided. ValueError for anything that JSON cannot give back unchanged; a tuple counts as a list."""
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("keys must be strings")
        for item in value.values():
            _check_json(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_json(item)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("numbers must be finite")
    elif not (value is None or isinstance(value, (str, int))):
        raise ValueError(f"not a JSON value: {type(value).__name__}")


def canonical_json(value: object) -> str:
    """The one text for a JSON value: keys sorted at every level, no spaces, non-ASCII characters kept as they are.
    1 and 1.0 stay different. ValueError (from _check_json) for what is not JSON, such as NaN or a key that is not a
    string."""
    _check_json(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def config_hash(config: Mapping[str, object], ignore: Collection[str] = VOLATILE) -> str:
    """SHA-256 (hex) of the UTF-8 bytes of canonical_json(config) without the top-level keys in ignore. Nested keys are
    never ignored, and a key nobody listed always counts. Ignored settings are removed first, so they may hold
    anything, such as a Path."""
    kept = {key: value for key, value in config.items() if key not in ignore}
    return hashlib.sha256(canonical_json(kept).encode()).hexdigest()


def group_id(spec: RunSpec) -> str:
    """SHA-256 (hex) of canonical_json([commit, patch, config_hash(config), data, environment]): equal for two runs
    that differ only in seed and in ignored settings."""
    parts = [spec.commit, spec.patch, config_hash(spec.config), spec.data, spec.environment]
    return hashlib.sha256(canonical_json(parts).encode()).hexdigest()


# ---------------------------------------------------------------- metric log
def encode_record(record: Record) -> bytes:
    """Provided. One line of JSON with its newline. A metric that is not finite is written as "nan", "inf" or "-inf",
    since JSON has no such numbers and a diverged loss is worth keeping."""
    metrics: dict[str, float | str] | None = None
    if record.metrics is not None:
        metrics = {
            name: float(value) if math.isfinite(value) else str(float(value)) for name, value in record.metrics.items()
        }
    line = {"attempt": record.attempt, "step": record.step, "time_s": record.time_s, "metrics": metrics}
    return (canonical_json(line) + "\n").encode()


def decode_record(line: bytes) -> Record:
    """Provided. The inverse of encode_record. ValueError for a damaged line."""
    try:
        raw = json.loads(line)
        metrics = raw["metrics"]
        if metrics is not None:
            metrics = {name: float(value) for name, value in metrics.items()}
        return Record(int(raw["attempt"]), int(raw["step"]), float(raw["time_s"]), metrics)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError(f"damaged line: {line[:80]!r}") from error


def read_log(path: Path) -> list[Record]:
    """The records of a log, in order; [] when the file does not exist. Bytes after the last newline are a line that a
    crash cut short: they are left out, even when they happen to parse. Any other damaged line is a ValueError, since a
    crash while appending cannot cause it. The file is not changed."""
    if not path.exists():
        return []
    complete = path.read_bytes().split(b"\n")[:-1]
    return [decode_record(line) for line in complete]


class RunLog:
    """Writer of one run's log. Creating it starts a new attempt that goes on from a checkpoint.

    Three things are left to the caller. One writer at a time: two live attempts on one file mix their values, and no
    reader can tell. The same run: a changed configuration, data or code belongs in a new log. A write that failed, such
    as on a full disk: make a new RunLog, which cuts off what the failed write left."""

    path: Path
    clock: Callable[[], float]
    attempt: int  # number of this attempt, from 1
    last_step: int  # the last step logged, or from_step

    def __init__(self, path: Path, from_step: int, clock: Callable[[], float]) -> None:
        """Cut off a torn last line, then append a start record: attempt = 1 + the highest attempt in the log (0 for an
        empty one), step = from_step, metrics None. Complete lines are never changed or removed. ValueError, with
        nothing written, when from_step < 0, when from_step > 0 and the log has no complete record, or when
        read_log refuses the log."""
        records = read_log(path)
        if from_step < 0:
            raise ValueError("from_step must not be negative")
        if from_step > 0 and not records:
            raise ValueError("resuming a run whose log is missing")
        if path.exists():
            data = path.read_bytes()
            if not data.endswith(b"\n"):
                with path.open("r+b") as file:
                    file.truncate(data.rfind(b"\n") + 1)
        self.path = path
        self.clock = clock
        self.attempt = 1 + max((record.attempt for record in records), default=0)
        self.last_step = from_step
        self._append(Record(self.attempt, from_step, clock(), None))

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        """Append one record at the current time. ValueError, with nothing written, unless step is greater than every
        step this attempt has logged and than its from_step."""
        if step <= self.last_step:
            raise ValueError(f"step {step} after step {self.last_step}")
        self._append(Record(self.attempt, step, self.clock(), dict(metrics)))
        self.last_step = step

    def _append(self, record: Record) -> None:
        """Provided. A real tracker also calls os.fsync, at least before each checkpoint."""
        with self.path.open("ab") as file:
            file.write(encode_record(record))


def effective_curve(records: Sequence[Record], metric: str) -> dict[int, float]:
    """step -> value of one metric, as if the run had never stopped, in increasing order of step. A start record at step
    s takes back every value logged before it for a step > s: that work was lost and is done again. Records without the
    metric are skipped."""
    curve: dict[int, float] = {}
    for record in records:
        if record.metrics is None:
            curve = {step: value for step, value in curve.items() if step <= record.step}
        elif metric in record.metrics:
            curve[record.step] = record.metrics[metric]
    return curve


def missing_steps(curve: Mapping[int, float], every: int, last_step: int) -> list[int]:
    """The multiples of every in 1..last_step that the curve lacks, increasing. ValueError when every < 1."""
    if every < 1:
        raise ValueError("every must be positive")
    return [step for step in range(every, last_step + 1, every) if step not in curve]


def active_seconds(records: Sequence[Record]) -> float:
    """Time spent running: for each attempt, the time of its last record minus the time of its start record, summed.
    Waiting between attempts does not count; steps that were done twice count twice."""
    spans: dict[int, tuple[float, float]] = {}
    for record in records:
        first, _ = spans.get(record.attempt, (record.time_s, record.time_s))
        spans[record.attempt] = (first, record.time_s)
    return sum(last - first for first, last in spans.values())


# ---------------------------------------------------------------- comparing runs
def comparison_table(results: Sequence[RunResult]) -> list[GroupRow]:
    """One row per group. Groups in which every seed finished come first, by mean loss, then the others; ties and the
    others by group name. A group with a failed seed (loss None or not finite) has no mean: averaging the seeds that
    survived would reward an unstable configuration.

    ValueError when results is empty, when the runs do not all share one protocol and one number of steps, or when a
    seed appears twice in a group."""
    if not results:
        raise ValueError("nothing to compare")
    if len({(result.protocol, result.steps) for result in results}) > 1:
        raise ValueError("runs differ in evaluation protocol or training budget")
    if len({(result.group, result.seed) for result in results}) < len(results):
        raise ValueError("a seed appears twice in one group")
    groups: dict[str, list[float | None]] = {}
    for result in results:
        groups.setdefault(result.group, []).append(result.loss)
    rows = [_summarise(group, losses) for group, losses in groups.items()]
    return sorted(rows, key=lambda row: (row.mean is None, row.mean or 0.0, row.group))


def _summarise(group: str, losses: Sequence[float | None]) -> GroupRow:
    """Provided. One row of the table, with the counts and the rule for failed seeds that comparison_table states."""
    good = [loss for loss in losses if loss is not None and math.isfinite(loss)]
    failed = len(losses) - len(good)
    if failed:
        return GroupRow(group, len(good), failed, None, None)
    return GroupRow(group, len(good), 0, fmean(good), stdev(good) if len(good) > 1 else None)


def expected_best(k: int) -> float:
    """e_k, the mean of the largest of k independent standard normal values: the integral of x * k * phi(x) *
    Phi(x)**(k - 1), by the trapezoidal rule on 20 001 equally spaced points of [-10, 10]. ValueError when k < 1."""
    if k < 1:
        raise ValueError("k must be positive")
    x = np.linspace(-10.0, 10.0, 20_001)
    density = np.exp(-(x**2) / 2) / math.sqrt(2 * math.pi)
    cumulative = np.array([math.erfc(-value / math.sqrt(2)) / 2 for value in x])
    return float(np.trapezoid(x * k * density * cumulative ** (k - 1), x))


def estimate_noise(losses: NDArray[np.float64], k: int) -> NoiseEstimate:
    """From losses[configuration, seed], split the spread in two and predict the optimism of the best of k runs.

    With m seeds per row: seed_sd**2 is the mean of the row variances (ddof 1); config_sd**2 is the variance of the row
    means (ddof 1) minus seed_sd**2 / m, or 0 if that is negative. optimism = expected_best(k) * seed_sd**2 /
    sqrt(seed_sd**2 + config_sd**2), and 0 when both are 0. ValueError unless losses is a finite 2-D array with at least
    two rows and two columns."""
    losses = np.asarray(losses, dtype=np.float64)
    if losses.ndim != 2 or min(losses.shape) < 2 or not np.isfinite(losses).all():
        raise ValueError("need finite losses of two or more configurations and seeds")
    within = float(losses.var(axis=1, ddof=1).mean())
    between = max(0.0, float(losses.mean(axis=1).var(ddof=1)) - within / losses.shape[1])
    total = within + between
    optimism = expected_best(k) * within / math.sqrt(total) if total > 0 else 0.0
    return NoiseEstimate(math.sqrt(within), math.sqrt(between), optimism)


def confirm(search: Sequence[RunResult], fresh: Sequence[RunResult]) -> Confirmation:
    """The group with the lowest single loss in search (ties by group name; failed runs cannot win), and its
    mean loss with standard error (sd with ddof 1 / sqrt(count)) on the fresh runs of that group. Fresh runs of other
    groups are not used.

    ValueError when no search run finished, or when comparison_table would refuse the search runs, or the fresh runs of
    the winner (a seed twice, different protocols or numbers of steps). ValueError also when the winner has fewer than
    two fresh runs, or when one of them failed, has a seed that search used for the winner, or has another number of
    steps than the search. The fresh runs may use another protocol than the search, such as a test set."""
    finished = [run for run in search if run.loss is not None and math.isfinite(run.loss)]
    if not finished:
        raise ValueError("no search run finished")
    comparison_table(search)  # refuses runs that cannot be compared
    best = min(finished, key=lambda run: (run.loss, run.group))
    used = {run.seed for run in search if run.group == best.group}
    chosen = [run for run in fresh if run.group == best.group]
    if used & {run.seed for run in chosen}:
        raise ValueError("a fresh run repeats a seed of the search")
    if any(run.steps != best.steps for run in chosen):
        raise ValueError("fresh runs need the training budget of the search")
    (row,) = comparison_table(chosen)
    if best.loss is None or row.mean is None or row.sd is None:
        raise ValueError("need two or more fresh runs of the winner, all finished")
    return Confirmation(best.group, best.loss, row.mean, row.sd / math.sqrt(row.finished))


# ---------------------------------------------------------------- search
def successive_halving(
    runs: Sequence[Hashable], train: Callable[[Hashable, int], float], first_steps: int, eta: int, rungs: int
) -> HalvingResult:
    """Score every run at first_steps, keep the best 1/eta, train those eta times as long, and so on for rungs rungs.

    train(run, steps) brings a run to steps training steps in total, going on from where it stopped, and returns its
    loss. A run fails when train raises TrainingFailed or returns a loss that is not finite; other exceptions are not
    caught. A failed run never goes on. Of n runs scored at a rung, the max(1, n // eta) with the lowest loss go on, or
    fewer when fewer finished; equal losses are decided by the order in runs. After the last rung the lowest loss wins,
    ties by the same order. total_steps counts each step of each run once; a failed run is charged as if it had reached
    the rung.

    ValueError when runs is empty or has a duplicate, first_steps < 1, eta < 2 or rungs < 1. RuntimeError when every run
    of a rung fails."""
    if not runs or len(set(runs)) < len(runs) or first_steps < 1 or eta < 2 or rungs < 1:
        raise ValueError("need distinct runs, first_steps >= 1, eta >= 2 and rungs >= 1")
    alive, history, total, done = list(runs), [], 0, 0
    for index in range(rungs):
        steps = first_steps * eta**index
        total += len(alive) * (steps - done)
        losses = {run: _score(train, run, steps) for run in alive}
        history.append(Rung(steps, losses))
        finished = [(loss, position) for position, loss in enumerate(losses.values()) if loss is not None]
        if not finished:
            raise RuntimeError(f"every run failed at {steps} steps")
        ranked = [alive[position] for _, position in sorted(finished)]
        best_loss = min(finished)[0]
        winner = ranked[0]
        survivors = set(ranked[: max(1, len(alive) // eta)])
        alive = [run for run in alive if run in survivors]
        done = steps
    return HalvingResult(winner, best_loss, tuple(history), total)


def _score(train: Callable[[Hashable, int], float], run: Hashable, steps: int) -> float | None:
    """Provided. The loss of a run, or None when it failed."""
    try:
        loss = train(run, steps)
    except TrainingFailed:
        return None
    return loss if math.isfinite(loss) else None


def main() -> None:
    """Twenty configurations that differ by less than the noise between seeds: what the best score hides, on average
    over 500 searches."""
    rng = np.random.default_rng(0)
    seed_sd, config_sd, searches = 0.02, 0.01, 500
    search_losses, fresh_losses = [], []
    for _ in range(searches):
        means = 2.60 + config_sd * rng.standard_normal(20)
        first = means + seed_sd * rng.standard_normal(20)
        search = [RunResult(f"c{i:02}", 0, "val-v1", 1000, float(loss)) for i, loss in enumerate(first)]
        fresh = [
            RunResult(f"c{i:02}", seed, "val-v1", 1000, float(mean + seed_sd * rng.standard_normal()))
            for i, mean in enumerate(means)
            for seed in range(1, 5)
        ]
        found = confirm(search, fresh)
        search_losses.append(found.search_loss)
        fresh_losses.append(found.fresh_mean)
    print(f"score of the winner {fmean(search_losses):.4f}, on fresh seeds {fmean(fresh_losses):.4f}")
    predicted = expected_best(20) * seed_sd**2 / math.hypot(seed_sd, config_sd)
    print(f"measured optimism {fmean(fresh_losses) - fmean(search_losses):.4f}, predicted {predicted:.4f}")


if __name__ == "__main__":
    main()
