import numpy as np
from cafemmf.mcdm import nondominated, ahp_weights, METHODS, rank_from_scores, kendall_w, cri, rank_stability
from cafemmf.mcdm.consensus import rank_matrix

BEN = np.array([True, True, False])


def test_pareto():
    X = np.array([[0.9, 0.8, 10], [0.8, 0.7, 12], [0.95, 0.6, 5], [0.5, 0.5, 50]])
    assert set(nondominated(X, BEN)) == {0, 2}


def test_ahp_consistent_matrix():
    w_true = np.array([0.5, 0.3, 0.2])
    P = w_true[:, None] / w_true[None, :]
    w, lam, ci, cr = ahp_weights(P)
    np.testing.assert_allclose(w, w_true, atol=1e-9)
    assert abs(lam - 3) < 1e-9 and cr < 1e-9


def test_all_methods_pick_dominant_alternative():
    X = np.array([[0.95, 0.9, 5], [0.8, 0.7, 20], [0.7, 0.6, 30], [0.6, 0.5, 40]])
    w = np.array([0.4, 0.4, 0.2])
    for name, f in METHODS.items():
        r = rank_from_scores(f(X, w, BEN))
        assert r[0] == 1, name


def test_consensus_measures():
    X = np.array([[0.95, 0.9, 5], [0.8, 0.7, 20], [0.7, 0.6, 30], [0.6, 0.5, 40]])
    w = np.array([0.4, 0.4, 0.2])
    Rk = rank_matrix(X, w, BEN)
    assert abs(kendall_w(Rk) - 1.0) < 1e-12
    assert np.allclose(cri(Rk), 1.0)
    top, rho = rank_stability(X, w, BEN, n_runs=50)
    assert top == 1.0 and rho > 0.99
