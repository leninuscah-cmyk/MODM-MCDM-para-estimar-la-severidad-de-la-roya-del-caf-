"""Pruebas estadísticas para comparar configuraciones (Demšar, 2006)."""
from __future__ import annotations
import numpy as np
from scipy import stats

# Valores críticos q_0.05 de Nemenyi (rango studentizado / sqrt(2)) para k = 2..10 (Demšar, 2006).
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def wilcoxon_paired(x, y):
    """Prueba de rangos con signo de Wilcoxon, bilateral y exacta, para mediciones pareadas."""
    r = stats.wilcoxon(x, y, alternative="two-sided", method="exact")
    return float(r.statistic), float(r.pvalue)


def holm(pvalues):
    """Ajuste de Holm (1979). Devuelve los p ajustados en el orden original."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def friedman(scores):
    """scores: matriz (N bloques × k tratamientos). Devuelve estadístico, p y rangos medios."""
    scores = np.asarray(scores, float)
    st, p = stats.friedmanchisquare(*scores.T)
    ranks = np.apply_along_axis(lambda r: stats.rankdata(-r), 1, scores).mean(0)
    return float(st), float(p), ranks


def nemenyi_cd(k: int, n: int) -> float:
    """Diferencia crítica de Nemenyi para k tratamientos y n bloques (alfa = 0,05)."""
    return Q05[k] * np.sqrt(k * (k + 1) / (6.0 * n))
