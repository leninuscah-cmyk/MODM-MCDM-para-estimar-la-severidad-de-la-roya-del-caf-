"""Generador procedimental de hojas de café con roya y control del dominio de captura.

Cada imagen se acompaña de su verdad de terreno a nivel de píxel (fondo, hoja sana,
área sintomática), de modo que el porcentaje de área afectada y el nivel de severidad
se conocen exactamente. El dominio «fuente» emula fotografías de laboratorio (fondo
claro y uniforme, iluminación neutra); el dominio «objetivo» emula capturas de campo con
teléfono (suelo y follaje de fondo, cambios de iluminación, sombras, desenfoque y ruido).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2

from .scales import oirsa_level

# Rango de porcentaje de área afectada muestreado para cada nivel OIRSA.
LEVEL_PCT = {0: (0.0, 0.0), 1: (0.8, 5.0), 2: (6.0, 20.0), 3: (21.0, 50.0), 4: (51.0, 65.0)}
BG, LEAF, LESION = 0, 1, 2


@dataclass
class Sample:
    image: np.ndarray      # RGB uint8 (H, W, 3)
    labels: np.ndarray     # uint8 (H, W): 0 fondo, 1 hoja sana, 2 área sintomática
    pct: float             # porcentaje real de área foliar afectada
    level: int             # nivel OIRSA real (0–4)
    domain: str


def _smooth_noise(rng, size, cells=6):
    small = rng.random((cells, cells)).astype(np.float32)
    return cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)


def _leaf_mask(rng, size):
    cx, cy = size / 2 + rng.uniform(-6, 6), size / 2 + rng.uniform(-6, 6)
    a = size * rng.uniform(0.36, 0.44)          # semieje mayor
    b = a * rng.uniform(0.42, 0.55)              # semieje menor
    t = np.linspace(0, 2 * np.pi, 120)
    x = a * np.cos(t)
    y = b * np.sin(t) * (1 - 0.25 * np.cos(t))   # base más ancha, ápice agudo
    ang = rng.uniform(0, np.pi)
    xr = cx + x * np.cos(ang) - y * np.sin(ang)
    yr = cy + x * np.sin(ang) + y * np.cos(ang)
    pts = np.stack([xr, yr], 1).round().astype(np.int32)
    m = np.zeros((size, size), np.uint8)
    cv2.fillPoly(m, [pts], 1, lineType=cv2.LINE_8)
    tip = (int(cx + a * np.cos(ang)), int(cy + a * np.sin(ang)))
    base = (int(cx - a * np.cos(ang)), int(cy - a * np.sin(ang)))
    return m.astype(bool), tip, base, ang


def _background(rng, size, domain):
    if domain == "source":
        g = rng.uniform(205, 235)
        grad = np.linspace(-8, 8, size, dtype=np.float32)[None, :, None]
        bg = np.full((size, size, 3), g, np.float32) + grad
        return bg
    # Campo: suelo pardo con textura y manchas de follaje oscuro.
    soil = np.array([rng.uniform(95, 140), rng.uniform(70, 100), rng.uniform(45, 70)], np.float32)
    tex = _smooth_noise(rng, size, 10)[..., None] * 50 - 25
    bg = soil[None, None, :] + tex
    foliage = (_smooth_noise(rng, size, 5) > rng.uniform(0.55, 0.7))
    dark_green = np.array([rng.uniform(30, 55), rng.uniform(60, 90), rng.uniform(25, 45)], np.float32)
    bg[foliage] = dark_green + tex[foliage]
    return bg


def make_leaf(rng: np.random.Generator, level: int, domain: str = "source", size: int = 128) -> Sample:
    """Genera una hoja del nivel OIRSA indicado en el dominio indicado. Si la última lesión
    añadida desplaza el porcentaje fuera del rango del nivel, la hoja se regenera."""
    for _ in range(50):
        s = _make_leaf(rng, level, domain, size)
        if s.level == level:
            return s
    return s


def _make_leaf(rng, level, domain, size):
    leaf, tip, base, ang = _leaf_mask(rng, size)
    img = _background(rng, size, domain)
    green = np.array([rng.uniform(45, 75), rng.uniform(110, 150), rng.uniform(40, 65)], np.float32)
    if domain == "target":
        green *= rng.uniform(0.8, 1.1)
        green[0] += rng.uniform(0, 25)            # follaje más amarillento en campo
    shade = _smooth_noise(rng, size, 5)[..., None] * 30 - 15
    img[leaf] = (green[None, :] + shade[leaf])
    # Nervadura central y secundarias.
    veins = np.zeros((size, size), np.uint8)
    cv2.line(veins, base, tip, 1, 1)
    for k in np.linspace(0.2, 0.8, 5):
        px = int(base[0] + (tip[0] - base[0]) * k); py = int(base[1] + (tip[1] - base[1]) * k)
        for sgn in (-1, 1):
            a2 = ang + sgn * 0.9
            cv2.line(veins, (px, py), (int(px + 22 * np.cos(a2)), int(py + 22 * np.sin(a2))), 1, 1)
    vm = (veins > 0) & leaf
    img[vm] = img[vm] * 0.85 + 25

    lesion = np.zeros((size, size), bool)
    target_pct = rng.uniform(*LEVEL_PCT[level]) if level > 0 else 0.0
    leaf_area = leaf.sum()
    ys, xs = np.nonzero(leaf)
    core_col = np.array([rng.uniform(215, 240), rng.uniform(120, 150), rng.uniform(20, 45)], np.float32)
    halo_col = np.array([rng.uniform(190, 215), rng.uniform(185, 205), rng.uniform(60, 90)], np.float32)
    if domain == "target":
        core_col *= rng.uniform(0.75, 1.0)          # soros más pardos en campo
    guard = 0
    while level > 0 and 100.0 * lesion.sum() / leaf_area < target_pct and guard < 400:
        guard += 1
        i = rng.integers(len(xs))
        r = rng.uniform(1.8, 3.5 + 0.06 * target_pct)
        halo = np.zeros((size, size), np.uint8); core = np.zeros((size, size), np.uint8)
        cv2.circle(halo, (int(xs[i]), int(ys[i])), int(round(r * 1.45)), 1, -1)
        cv2.circle(core, (int(xs[i]), int(ys[i])), max(1, int(round(r))), 1, -1)
        h = (halo > 0) & leaf; c = (core > 0) & leaf
        img[h & ~lesion] = halo_col
        img[c] = core_col + rng.normal(0, 8, (c.sum(), 3))
        lesion |= h
    pct = 100.0 * lesion.sum() / leaf_area
    labels = np.zeros((size, size), np.uint8)
    labels[leaf] = LEAF
    labels[lesion] = LESION

    if domain == "target":
        gamma = rng.uniform(0.7, 1.35)
        img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** gamma
        img *= np.array([rng.uniform(0.85, 1.15), 1.0, rng.uniform(0.8, 1.15)], np.float32)
        # Sombra con borde suave.
        yy, xx = np.mgrid[0:size, 0:size]
        th = rng.uniform(0, np.pi)
        d = (xx - size / 2) * np.cos(th) + (yy - size / 2) * np.sin(th) - rng.uniform(-30, 30)
        sh = 1 - rng.uniform(0.25, 0.45) / (1 + np.exp(-d / 6))
        img *= sh[..., None]
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.1))
        img += rng.normal(0, rng.uniform(4, 9), img.shape)
    else:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.2, 0.6))
        img += rng.normal(0, rng.uniform(2, 5), img.shape)
    image = np.clip(img, 0, 255).astype(np.uint8)
    return Sample(image, labels, float(pct), int(oirsa_level(pct)), domain)


def make_set(rng: np.random.Generator, n: int, domain: str, size: int = 128) -> list[Sample]:
    """Conjunto balanceado por nivel OIRSA (n/5 imágenes por nivel)."""
    levels = np.repeat(np.arange(5), int(np.ceil(n / 5)))[:n]
    rng.shuffle(levels)
    return [make_leaf(rng, int(l), domain, size) for l in levels]
