"""Chinchilla-style scaling law L(N, D) = E + A N^-alpha + B D^-beta: the loss surface, the compute-optimal
allocation under C = 6 N D in closed form, a variable-projection fit (grid over the exponents, non-negative least
squares for E, A, B), bootstrap intervals, and the cheapest model for a target loss when inference tokens are paid
for too."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

FLOPS_PER_PARAM_TOKEN_TRAIN = 6.0
FLOPS_PER_PARAM_TOKEN_INFER = 2.0


@dataclass(frozen=True)
class ScalingParams:
    E: float
    A: float
    B: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if min(self.E, self.A, self.B) < 0 or self.alpha <= 0 or self.beta <= 0:
            raise ValueError("need E, A, B >= 0 and alpha, beta > 0")


@dataclass(frozen=True)
class ScalingFit:
    params: ScalingParams
    sse: float  # sum of squared residuals of L


@dataclass(frozen=True)
class Allocation:
    n_params: float
    n_tokens: float
    flops: float  # training FLOPs 6 N D plus inference FLOPs 2 N D_inf where relevant


def _as_positive(name: str, values: np.ndarray | float) -> np.ndarray:
    arr = np.array(values, dtype=np.float64)
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(f"{name} must be finite and > 0")
    return arr


def _check_data(N: np.ndarray, D: np.ndarray, L: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, d, loss = _as_positive("N", N), _as_positive("D", D), _as_positive("L", L)
    if not (n.ndim == d.ndim == loss.ndim == 1 and n.shape == d.shape == loss.shape) or n.size < 3:
        raise ValueError("N, D, L must be 1-D of the same length >= 3")
    return n, d, loss


# ------------------------------------------------------------------ the law and its optimum
def predict_loss(params: ScalingParams, N: np.ndarray | float, D: np.ndarray | float) -> np.ndarray:
    """E + A * N**-alpha + B * D**-beta, elementwise (float64, broadcast). ValueError when N or D is not > 0."""
    n, d = _as_positive("N", N), _as_positive("D", D)
    loss: np.ndarray = params.E + params.A * n**-params.alpha + params.B * d**-params.beta
    return loss


def optimal_allocation(params: ScalingParams, flops: float) -> Allocation:
    """Minimise predict_loss under 6 N D = flops: with G = (alpha * A / (beta * B)) ** (1 / (alpha + beta)),
    N = G * (flops / 6) ** (beta / (alpha + beta)) and D = (flops / 6) / N. ValueError when flops <= 0 or A or B is 0."""
    c = float(_as_positive("flops", flops)) / FLOPS_PER_PARAM_TOKEN_TRAIN
    if params.A == 0 or params.B == 0:
        raise ValueError("A and B must be > 0 for an interior optimum")
    a, b = params.alpha, params.beta
    g = (a * params.A / (b * params.B)) ** (1.0 / (a + b))
    n_opt = g * c ** (b / (a + b))
    return Allocation(n_opt, c / n_opt, float(flops))


# ------------------------------------------------------------------ fitting
def nnls(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact non-negative least squares by enumerating supports: for every subset S of the columns (sizes 1..p, each
    size in itertools.combinations order), solve ordinary least squares on X[:, S] with np.linalg.lstsq; a subset is
    feasible when all its coefficients are >= 0. Return the coefficients (0 outside S) and the SSE of the feasible
    subset with the smallest SSE (the first one on ties; the zero vector with SSE = sum(y**2) when none is better).
    ValueError when X is not 2-D with len(y) rows or has more than 8 columns."""
    x, target = np.array(X, dtype=np.float64), np.array(y, dtype=np.float64)
    if x.ndim != 2 or target.ndim != 1 or x.shape[0] != target.size or x.shape[1] > 8:
        raise ValueError("X must be (n, p) with p <= 8 and y of length n")
    best_coef, best_sse = np.zeros(x.shape[1]), float(target @ target)
    for size in range(1, x.shape[1] + 1):
        for cols in combinations(range(x.shape[1]), size):
            sub = x[:, list(cols)]
            coef = np.linalg.lstsq(sub, target, rcond=None)[0]
            if np.any(coef < 0):
                continue
            resid = target - sub @ coef
            sse = float(resid @ resid)
            if sse < best_sse:
                best_coef = np.zeros(x.shape[1])
                best_coef[list(cols)] = coef
                best_sse = sse
    return best_coef, best_sse


def fit_given_exponents(N: np.ndarray, D: np.ndarray, L: np.ndarray, alpha: float, beta: float) -> ScalingFit:
    """For fixed exponents the law is linear in (E, A, B): nnls on the columns [1, N**-alpha, D**-beta]."""
    n, d, loss = _check_data(N, D, L)
    design = np.column_stack([np.ones_like(n), n**-alpha, d**-beta])
    (e, a, b), sse = nnls(design, loss)
    return ScalingFit(ScalingParams(float(e), float(a), float(b), alpha, beta), sse)


def fit_scaling_law(N: np.ndarray, D: np.ndarray, L: np.ndarray, alphas: np.ndarray, betas: np.ndarray) -> ScalingFit:
    """Variable projection on a grid: fit_given_exponents for every alpha in alphas (outer loop) and beta in betas
    (inner loop), in the given order; return the fit with the smallest SSE (the first one on ties). ValueError when a
    grid is empty or holds a value <= 0."""
    grid_a, grid_b = _as_positive("alphas", alphas).ravel(), _as_positive("betas", betas).ravel()
    if grid_a.size == 0 or grid_b.size == 0:
        raise ValueError("grids must not be empty")
    best: ScalingFit | None = None
    for alpha in grid_a:
        for beta in grid_b:
            fit = fit_given_exponents(N, D, L, float(alpha), float(beta))
            if best is None or fit.sse < best.sse:
                best = fit
    assert best is not None
    return best


def bootstrap_fits(
    N: np.ndarray,
    D: np.ndarray,
    L: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> list[ScalingFit]:
    """n_boot refits on resampled runs: replicate i draws idx = rng.integers(0, n, size=n) (one call per replicate, in
    order) and fits fit_scaling_law(N[idx], D[idx], L[idx], alphas, betas). ValueError when n_boot < 1."""
    n, d, loss = _check_data(N, D, L)
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    fits = []
    for _ in range(n_boot):
        idx = rng.integers(0, n.size, size=n.size)
        fits.append(fit_scaling_law(n[idx], d[idx], loss[idx], alphas, betas))
    return fits


def percentile_interval(values: np.ndarray, level: float) -> tuple[float, float]:
    """(np.percentile(values, 50 * (1 - level)), np.percentile(values, 50 * (1 + level))). ValueError unless
    0 < level < 1 and values is non-empty."""
    v = np.array(values, dtype=np.float64).ravel()
    if v.size == 0 or not 0.0 < level < 1.0:
        raise ValueError("need values and 0 < level < 1")
    return float(np.percentile(v, 50 * (1 - level))), float(np.percentile(v, 50 * (1 + level)))


# ------------------------------------------------------------------ inference-aware sizing
def tokens_for_loss(params: ScalingParams, n_params: float, target_loss: float) -> float:
    """D such that predict_loss(params, n_params, D) == target_loss: (B / (target - E - A N**-alpha)) ** (1 / beta);
    math.inf when target <= E + A N**-alpha (this N can never reach the target). ValueError when n_params <= 0."""
    n = float(_as_positive("n_params", n_params))
    gap = target_loss - params.E - params.A * n**-params.alpha
    if gap <= 0:
        return float("inf")
    return float((params.B / gap) ** (1.0 / params.beta))


def cheapest_model(
    params: ScalingParams, target_loss: float, inference_tokens: float, n_grid: np.ndarray
) -> Allocation:
    """Among N in n_grid, the model reaching target_loss with the least total FLOPs 6 N D + 2 N inference_tokens, where
    D = tokens_for_loss(params, N, target_loss); infeasible N (D infinite) are skipped; the first N wins on ties.
    ValueError when inference_tokens < 0, n_grid has a value <= 0, or no N is feasible."""
    if inference_tokens < 0:
        raise ValueError("inference_tokens must be >= 0")
    best: Allocation | None = None
    for n in _as_positive("n_grid", n_grid).ravel():
        d = tokens_for_loss(params, float(n), target_loss)
        if not np.isfinite(d):
            continue
        cost = FLOPS_PER_PARAM_TOKEN_TRAIN * n * d + FLOPS_PER_PARAM_TOKEN_INFER * n * inference_tokens
        if best is None or cost < best.flops:
            best = Allocation(float(n), d, float(cost))
    if best is None:
        raise ValueError("no N in n_grid can reach target_loss")
    return best


if __name__ == "__main__":
    chinchilla = ScalingParams(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)
    opt = optimal_allocation(chinchilla, 5.76e23)
    print(
        f"Gopher budget 5.76e23: N* = {opt.n_params:.3e}, D* = {opt.n_tokens:.3e}, D/N = {opt.n_tokens / opt.n_params:.1f}"
    )
    rng = np.random.default_rng(0)
    n = np.repeat(np.geomspace(5e7, 2e9, 6), 3)
    d = np.tile([2e9, 8e9, 3.2e10], 6)
    loss = predict_loss(chinchilla, n, d) * np.exp(rng.normal(0, 0.005, n.size))
    grid = np.round(np.arange(0.2, 0.61, 0.01), 2)
    fit = fit_scaling_law(n, d, loss, grid, grid)
    print("fit", fit.params, f"sse {fit.sse:.2e}")
