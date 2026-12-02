"""Percentile bootstrap over sequences (PREREG section 6 and 11)."""
import numpy as np

N_BOOT = 10000


def bootstrap_ci(diffs, n_boot=N_BOOT, seed=0):
    """95% percentile interval of the mean of paired per-sequence differences.

    A fresh numpy.random.default_rng(seed) per call; indices drawn in one call of shape (n_boot, n);
    numpy.percentile with its default (linear) method at 2.5 and 97.5.
    """
    x = np.asarray(diffs, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("need a non-empty 1-D array")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
