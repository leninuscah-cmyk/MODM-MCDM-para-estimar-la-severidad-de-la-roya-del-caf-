"""Fase F2: estimación del porcentaje de área afectada y del nivel de severidad.

Candidatos:
  - RuleOIRSA: convierte el porcentaje estimado por F1 con la regla de la escala OIRSA.
  - LogisticLevel: regresión logística multinomial sobre descriptores de la máscara.
  - BoostedLevel: gradient boosting sobre los mismos descriptores.
Los candidatos entrenables aprenden a corregir el sesgo de la segmentación de F1.
"""
from __future__ import annotations
import pickle
import numpy as np
import cv2
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .scales import oirsa_level

LEAF, LESION = 1, 2


def mask_descriptors(lab_map: np.ndarray) -> dict:
    leaf_px = int((lab_map > 0).sum())
    les = (lab_map == LESION).astype(np.uint8)
    les_px = int(les.sum())
    pct = 100.0 * les_px / leaf_px if leaf_px else 0.0
    n, _, stats, cent = cv2.connectedComponentsWithStats(les, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
    return {"pct": pct, "n_lesions": int(n - 1), "mean_lesion_px": float(areas.mean()),
            "leaf_frac": leaf_px / lab_map.size,
            "centroids": cent[1:].tolist() if n > 1 else []}


def descriptor_vector(d: dict) -> np.ndarray:
    return np.array([d["pct"], np.log1p(d["pct"]), d["n_lesions"], np.log1p(d["mean_lesion_px"]), d["leaf_frac"]])


class LevelEstimator:
    name = "base"
    trainable = False

    def fit(self, descs, levels):
        return self

    def predict(self, d: dict) -> int:
        raise NotImplementedError

    def size_kb(self) -> float:
        return len(pickle.dumps(self)) / 1024.0


class RuleOIRSA(LevelEstimator):
    name = "Regla"

    def predict(self, d):
        return int(oirsa_level(d["pct"]))


class _Learned(LevelEstimator):
    trainable = True

    def fit(self, descs, levels):
        X = np.array([descriptor_vector(d) for d in descs])
        self.model.fit(X, np.asarray(levels))
        return self

    def predict(self, d):
        return int(self.model.predict(descriptor_vector(d)[None, :])[0])


class LogisticLevel(_Learned):
    name = "LogReg"

    def __init__(self):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=3.0))


class BoostedLevel(_Learned):
    name = "GBNivel"

    def __init__(self, seed=0):
        self.model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=8, learning_rate=0.1,
                                                    random_state=seed)


ESTIMATORS = {"Regla": RuleOIRSA, "LogReg": LogisticLevel, "GBNivel": BoostedLevel}
