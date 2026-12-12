"""Consenso entre métodos y estabilidad del ranking ante perturbaciones de los pesos."""
from __future__ import annotations
import numpy as np
from scipy.stats import spearmanr

from .methods import METHODS, rank_from_scores


def rank_matrix(X, w, benefit, methods=None):
    methods = methods or METHODS
    return np.array([rank_from_scores(f(X, w, benefit)) for f in methods.values()])


def consensus_ranking(Rk):
    """Ranking de consenso por rango medio (Borda) sobre la matriz de rangos (métodos × alternativas)."""
    return rank_from_scores(-Rk.mean(0))


def kendall_w(Rk):
    """Coeficiente de concordancia W de Kendall entre m métodos que ordenan n alternativas."""
    m, n = Rk.shape
    R = Rk.sum(0)
    S = ((R - R.mean()) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


def cri(Rk):
    """Índice de consenso por alternativa: 1 − desviación media absoluta de sus rangos respecto
    de su mediana, normalizada por (n − 1). Vale 1 cuando todos los métodos coinciden."""
    m, n = Rk.shape
    med = np.median(Rk, 0)
    return 1.0 - np.abs(Rk - med).mean(0) / (n - 1)


def rank_stability(X, w, benefit, delta=0.10, n_runs=500, seed=0, methods=None):
    """Perturba cada peso de forma uniforme en ±delta (relativo), renormaliza y recalcula el
    ranking de consenso. Devuelve la proporción de corridas en que se conserva la primera
    alternativa y la correlación de Spearman media con el ranking original."""
    rng = np.random.default_rng(seed)
    base = consensus_ranking(rank_matrix(X, w, benefit, methods))
    top = int(np.argmin(base))
    same, rho = 0, []
    for _ in range(n_runs):
        wp = w * (1 + rng.uniform(-delta, delta, len(w)))
        wp /= wp.sum()
        r = consensus_ranking(rank_matrix(X, wp, benefit, methods))
        same += int(np.argmin(r) == top)
        rho.append(spearmanr(base, r).statistic)
    return same / n_runs, float(np.mean(rho))
