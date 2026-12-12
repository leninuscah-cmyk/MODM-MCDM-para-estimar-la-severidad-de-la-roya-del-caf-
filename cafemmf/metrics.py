"""Métricas de concordancia y de clasificación, con intervalos de confianza por bootstrap."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import f1_score


def weighted_kappa(a, b, n_classes: int = 5, weights: str = "quadratic") -> float:
    """Kappa de Cohen ponderado (Cohen, 1968). weights: 'quadratic', 'linear' o None."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    O = np.zeros((n_classes, n_classes))
    np.add.at(O, (a, b), 1)
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    i, j = np.indices((n_classes, n_classes))
    if weights == "quadratic":
        W = ((i - j) / (n_classes - 1)) ** 2
    elif weights == "linear":
        W = np.abs(i - j) / (n_classes - 1)
    else:
        W = (i != j).astype(float)
    den = (W * E).sum()
    return 1.0 - (W * O).sum() / den if den > 0 else 1.0


def f1_macro(a, b) -> float:
    return float(f1_score(a, b, average="macro", labels=list(range(5)), zero_division=0))


def bootstrap_ci(fn, a, b, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Intervalo de confianza percentil para una métrica pareada fn(a, b)."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    vals = np.array([fn(a[k], b[k]) for k in idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
