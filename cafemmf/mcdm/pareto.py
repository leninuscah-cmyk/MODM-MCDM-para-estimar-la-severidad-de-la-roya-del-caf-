"""Capa MODM: filtro de dominancia de Pareto."""
from __future__ import annotations
import numpy as np


def nondominated(X, benefit) -> np.ndarray:
    """Índices de las alternativas no dominadas. benefit[j] es True si el criterio j se maximiza."""
    X = np.asarray(X, float)
    s = np.where(np.asarray(benefit), 1.0, -1.0)
    Y = X * s
    keep = []
    for i in range(len(Y)):
        dom = np.all(Y >= Y[i], axis=1) & np.any(Y > Y[i], axis=1)
        if not dom.any():
            keep.append(i)
    return np.array(keep, int)
