"""Capa MCDM: siete métodos de ordenamiento. Cada uno devuelve un puntaje en el que mayor es mejor."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata


def _minmax(X, benefit):
    X = np.asarray(X, float)
    lo, hi = X.min(0), X.max(0)
    rng = np.where(hi > lo, hi - lo, 1.0)
    N = (X - lo) / rng
    return np.where(benefit, N, 1.0 - N)


def topsis(X, w, benefit):
    X = np.asarray(X, float)
    R = X / np.sqrt((X ** 2).sum(0))
    V = R * w
    ideal = np.where(benefit, V.max(0), V.min(0))
    anti = np.where(benefit, V.min(0), V.max(0))
    dp = np.sqrt(((V - ideal) ** 2).sum(1)); dn = np.sqrt(((V - anti) ** 2).sum(1))
    return dn / (dp + dn)


def vikor(X, w, benefit, v=0.5):
    N = _minmax(X, benefit)               # 1 = mejor
    D = w * (1.0 - N)
    S, R = D.sum(1), D.max(1)
    q = lambda z: (z - z.min()) / (z.max() - z.min() + 1e-12)
    Q = v * q(S) + (1 - v) * q(R)
    return -Q


def promethee2(X, w, benefit):
    N = _minmax(X, benefit)
    diff = N[:, None, :] - N[None, :, :]
    pref = np.clip(diff, 0, None)          # función de preferencia lineal con p = rango
    pi = (pref * w).sum(2)
    n = len(N)
    return (pi.sum(1) - pi.sum(0)) / (n - 1)


def electre3(X, w, benefit, q=0.05, p=0.20, v=0.60):
    """ELECTRE III con umbrales relativos sobre datos normalizados; ordena por flujo neto de credibilidad."""
    N = _minmax(X, benefit)
    d = N[None, :, :] - N[:, None, :]       # d[a, b, j] = g_j(b) - g_j(a)
    c = np.clip((p - d) / (p - q), 0, 1)    # concordancia parcial de "a supera a b"
    C = (c * w).sum(2) / w.sum()
    D = np.clip((d - p) / (v - p), 0, 1)    # discordancia parcial
    S = C.copy()
    for j in range(N.shape[1]):
        m = D[:, :, j] > C
        S[m] *= ((1 - D[:, :, j]) / (1 - C + 1e-12))[m]
    np.fill_diagonal(S, 0)
    return S.sum(1) - S.sum(0)


def copras(X, w, benefit):
    X = np.asarray(X, float)
    D = X / X.sum(0) * w
    Sp = D[:, benefit].sum(1); Sm = D[:, ~np.asarray(benefit)].sum(1)
    if np.all(Sm == 0):
        return Sp
    return Sp + Sm.min() * Sm.sum() / (Sm * (Sm.min() / Sm).sum())


def reference_point(X, w, benefit, aspiration_q=0.75, rho=1e-3):
    """Función de logro (Wierzbicki) con aspiración en el cuantil 75 % de cada criterio."""
    N = _minmax(X, benefit)
    asp = np.quantile(N, aspiration_q, axis=0)
    g = w * (asp - N)
    return -(g.max(1) + rho * g.sum(1))


def tchebycheff(X, w, benefit, rho=1e-3):
    """Escalarización de Tchebycheff aumentada respecto del punto ideal."""
    N = _minmax(X, benefit)
    g = w * (1.0 - N)
    return -(g.max(1) + rho * g.sum(1))


METHODS = {"TOPSIS": topsis, "VIKOR": vikor, "PROMETHEE II": promethee2, "ELECTRE III": electre3,
           "COPRAS": copras, "Punto de referencia": reference_point, "Tchebycheff": tchebycheff}


def rank_from_scores(scores) -> np.ndarray:
    """Rango 1 = mejor; empates con rango medio."""
    return rankdata(-np.asarray(scores), method="average")
