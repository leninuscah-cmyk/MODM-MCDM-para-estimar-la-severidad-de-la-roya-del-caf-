"""Fase F1: segmentación de la hoja y del área sintomática (fondo / hoja sana / lesión).

Se ofrecen cuatro candidatos intercambiables con la misma interfaz:
  - HSVThreshold: umbrales fijos de color, calibrados en el dominio fuente.
  - KMeansColor: agrupamiento k-means en el espacio Lab con asignación de grupos por color.
  - GaussianPixel: clasificador gaussiano (QDA) de píxeles, entrenable.
  - BoostedPixel: clasificador de píxeles por gradient boosting, entrenable.
Todas las salidas pasan por el mismo posprocesamiento: se conserva la componente conexa
de hoja de mayor tamaño y se descartan lesiones fuera de ella.
"""
from __future__ import annotations
import pickle
import numpy as np
import cv2
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier

BG, LEAF, LESION = 0, 1, 2


def pixel_features(img: np.ndarray) -> np.ndarray:
    """Características de color por píxel: RGB, HSV (tono en seno y coseno) y Lab, en [0, 1]."""
    rgb = img.reshape(-1, 3).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32) / 255.0
    h = hsv[:, 0] * (2 * np.pi / 180.0)
    return np.column_stack([rgb, np.sin(h), np.cos(h), hsv[:, 1] / 255.0, hsv[:, 2] / 255.0, lab])


def postprocess(lab_map: np.ndarray) -> np.ndarray:
    leaf = (lab_map > 0).astype(np.uint8)
    leaf = cv2.morphologyEx(leaf, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(leaf, connectivity=8)
    out = np.zeros_like(lab_map)
    if n <= 1:
        return out
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    keep = cc == k
    out[keep] = LEAF
    les = (keep & (lab_map == LESION)).astype(np.uint8)
    les = cv2.morphologyEx(les, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    out[les.astype(bool)] = LESION
    return out


class Segmenter:
    name = "base"
    trainable = False

    def fit(self, images, label_maps, rng=None, px_per_image=700):
        return self

    def _raw(self, img):
        raise NotImplementedError

    def predict(self, img: np.ndarray) -> np.ndarray:
        return postprocess(self._raw(img))

    def size_kb(self) -> float:
        return len(pickle.dumps(self)) / 1024.0


class HSVThreshold(Segmenter):
    name = "HSV"

    def __init__(self, s_min=70, v_min=40, lesion_hue=(4, 33), lesion_s=90):
        self.s_min, self.v_min, self.lesion_hue, self.lesion_s = s_min, v_min, lesion_hue, lesion_s

    def _raw(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        out = np.zeros(h.shape, np.uint8)
        fg = (s >= self.s_min) & (v >= self.v_min)
        out[fg] = LEAF
        les = fg & (h >= self.lesion_hue[0]) & (h <= self.lesion_hue[1]) & (s >= self.lesion_s)
        out[les] = LESION
        return out


class KMeansColor(Segmenter):
    name = "KMeans"

    def __init__(self, k=5, seed=0):
        self.k, self.seed = k, seed

    def _raw(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        cv2.setRNGSeed(self.seed)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
        _, lbl, cen = cv2.kmeans(lab, self.k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        a, b = cen[:, 1] - 128, cen[:, 2] - 128           # a*: verde(-)/rojo(+), b*: azul(-)/amarillo(+)
        chroma = np.hypot(a, b)
        cls = np.full(self.k, BG, np.uint8)
        cls[(a < -8) & (chroma > 18)] = LEAF
        cls[(a > -2) & (b > 25) & (chroma > 30)] = LESION
        return cls[lbl.ravel()].reshape(img.shape[:2])


class _PixelModel(Segmenter):
    trainable = True
    model = None

    def fit(self, images, label_maps, rng=None, px_per_image=700):
        rng = rng or np.random.default_rng(0)
        X, y = [], []
        for img, lm in zip(images, label_maps):
            f = pixel_features(img); t = lm.ravel()
            idx = rng.choice(len(t), size=min(px_per_image, len(t)), replace=False)
            X.append(f[idx]); y.append(t[idx])
        self.model.fit(np.concatenate(X), np.concatenate(y))
        return self

    def _raw(self, img):
        return self.model.predict(pixel_features(img)).reshape(img.shape[:2]).astype(np.uint8)


class GaussianPixel(_PixelModel):
    name = "QDA"

    def __init__(self):
        self.model = QuadraticDiscriminantAnalysis(reg_param=0.05)


class BoostedPixel(_PixelModel):
    name = "GBoost"

    def __init__(self, seed=0):
        self.model = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=24, learning_rate=0.15,
                                                    random_state=seed)


SEGMENTERS = {"HSV": HSVThreshold, "KMeans": KMeansColor, "QDA": GaussianPixel, "GBoost": BoostedPixel}
