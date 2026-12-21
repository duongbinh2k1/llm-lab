import numpy as np

FIXED_SPLITS = 4  # one chunk count for every batch size: the reduction order of a row never changes


def heuristic_splits(batch: int) -> int:
    """How many K-chunks a library kernel would use: small batches get more chunks to keep every SM busy."""
    return max(1, 16 // max(batch, 1))


def splitk_matmul(x: np.ndarray, w: np.ndarray, n_splits: int) -> np.ndarray:
    """x @ w in FP32, with the K axis cut into `n_splits` consecutive chunks whose partial sums are added in order."""
    k = x.shape[1]
    if not 1 <= n_splits <= k:
        raise ValueError(f"n_splits must be in 1..{k}, got {n_splits}")
    out = np.zeros((x.shape[0], w.shape[1]), dtype=np.float32)
    for ks in np.array_split(np.arange(k), n_splits):
        partial = (x[:, None, ks] * w[ks].T[None, :, :]).sum(axis=-1, dtype=np.float32)
        out = out + partial
    return out


def library_matmul(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """What a library does: the chunk count follows the batch size."""
    return splitk_matmul(x, w, heuristic_splits(len(x)))


def batch_invariant_matmul(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Like library_matmul, but every row comes out bit-for-bit the same whatever else is in the batch."""
    return splitk_matmul(x, w, FIXED_SPLITS)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((512, 100)) / 22).astype(np.float32)
    batch = rng.standard_normal((8, 512)).astype(np.float32)
    alone = library_matmul(batch[:1], w)[0]
    together = library_matmul(batch, w)[0]
    print("library: same row, different bits:", int(np.sum(alone != together)), "of", alone.size)
    alone = batch_invariant_matmul(batch[:1], w)[0]
    together = batch_invariant_matmul(batch, w)[0]
    print("invariant: different bits:", int(np.sum(alone != together)))
