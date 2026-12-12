"""Ponderación de criterios con AHP (Saaty, 1990)."""
from __future__ import annotations
import numpy as np

RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def ahp_weights(P):
    """Pesos por vector propio principal, índice y razón de consistencia."""
    P = np.asarray(P, float)
    n = len(P)
    vals, vecs = np.linalg.eig(P)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w /= w.sum()
    lam = float(vals[k].real)
    ci = (lam - n) / (n - 1)
    cr = ci / RI[n] if RI[n] else 0.0
    return w, lam, ci, cr
