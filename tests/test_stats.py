import numpy as np
from cafemmf.stats import wilcoxon_paired, holm, friedman, nemenyi_cd


def test_wilcoxon_detects_consistent_gain():
    x = np.array([0.80, 0.82, 0.79, 0.85, 0.81, 0.83, 0.84, 0.80, 0.82, 0.86])
    y = x - np.array([0.05, 0.04, 0.06, 0.05, 0.03, 0.07, 0.04, 0.05, 0.06, 0.04])
    _, p = wilcoxon_paired(x, y)
    assert p < 0.01


def test_holm_monotone_and_bounded():
    adj = holm([0.01, 0.04, 0.03, 0.5])
    assert np.all(adj >= np.array([0.01, 0.04, 0.03, 0.5]))
    assert adj.max() <= 1.0
    assert abs(adj[0] - 0.04) < 1e-12


def test_friedman_and_cd():
    rng = np.random.default_rng(0)
    s = np.column_stack([rng.normal(m, 0.01, 10) for m in (0.9, 0.7, 0.5)])
    st, p, ranks = friedman(s)
    assert p < 0.001 and np.allclose(ranks, [1, 2, 3])
    assert 1.0 < nemenyi_cd(3, 10) < 1.1
