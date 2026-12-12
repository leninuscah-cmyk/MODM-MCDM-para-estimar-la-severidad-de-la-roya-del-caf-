import numpy as np
from sklearn.metrics import cohen_kappa_score
from cafemmf.metrics import weighted_kappa, f1_macro, bootstrap_ci


def test_kappa_matches_sklearn():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 5, 300)
    b = np.clip(a + rng.integers(-1, 2, 300), 0, 4)
    for w in ("quadratic", "linear"):
        assert abs(weighted_kappa(a, b, weights=w) - cohen_kappa_score(a, b, weights=w)) < 1e-10


def test_kappa_perfect_and_ordinal_penalty():
    a = np.array([0, 1, 2, 3, 4] * 10)
    assert weighted_kappa(a, a) == 1.0
    near = np.clip(a + 1, 0, 4)
    far = (a + 3) % 5
    assert weighted_kappa(a, near) > weighted_kappa(a, far)


def test_f1_and_bootstrap():
    a = np.array([0, 1, 2, 3, 4] * 20)
    assert f1_macro(a, a) == 1.0
    lo, hi = bootstrap_ci(weighted_kappa, a, np.clip(a + (a % 2), 0, 4), n_boot=200)
    assert 0 <= lo <= hi <= 1
