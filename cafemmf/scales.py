"""Conversión del porcentaje de área foliar afectada a escalas de severidad."""
from __future__ import annotations
import numpy as np

# OIRSA (Parraga-Alava et al., 2019): 1: 1–5 %, 2: 6–20 %, 3: 21–50 %, 4: > 50 %. Nivel 0: hoja sana.
OIRSA_EDGES = (0.0, 5.0, 20.0, 50.0)
# Escala porcentual de Esgario et al. (2020): sana < 0,1 %; muy baja ≤ 5 %; baja ≤ 10 %; alta ≤ 15 %; muy alta > 15 %.
ESGARIO_EDGES = (0.1, 5.0, 10.0, 15.0)
OIRSA_NAMES = ("sana", "1 (≤5 %)", "2 (5–20 %)", "3 (20–50 %)", "4 (>50 %)")
ESGARIO_NAMES = ("sana", "muy baja", "baja", "alta", "muy alta")


def oirsa_level(pct):
    """Nivel OIRSA (0–4) para uno o varios porcentajes de área afectada."""
    p = np.asarray(pct, dtype=float)
    lvl = np.where(p <= 0.0, 0, 1 + np.searchsorted(OIRSA_EDGES[1:], p, side="left"))
    return lvl.astype(int) if lvl.ndim else int(lvl)


def esgario_level(pct):
    """Nivel de la escala porcentual de Esgario et al. (2020), 0–4."""
    p = np.asarray(pct, dtype=float)
    lvl = np.where(p < ESGARIO_EDGES[0], 0, 1 + np.searchsorted(ESGARIO_EDGES[1:], p, side="left"))
    return lvl.astype(int) if lvl.ndim else int(lvl)
