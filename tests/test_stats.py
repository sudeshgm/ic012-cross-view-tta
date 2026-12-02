import numpy as np

from ic012.stats import bootstrap_ci


def test_bootstrap_deterministic_and_matches_definition():
    x = np.array([1.0, 2.0, 3.0, 10.0, -1.0, 0.5])
    a = bootstrap_ci(x)
    b = bootstrap_ci(x)
    assert a == b
    rng = np.random.default_rng(0)
    m = x[rng.integers(0, 6, size=(10000, 6))].mean(1)
    assert a == (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))
    assert a[0] < x.mean() < a[1]


def test_bootstrap_constant():
    assert bootstrap_ci([2.0] * 10) == (2.0, 2.0)
