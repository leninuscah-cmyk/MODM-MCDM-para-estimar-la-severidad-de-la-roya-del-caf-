"""Pipeline en cascada F1 → F2 → F3 → F4."""
from __future__ import annotations
import time
import numpy as np

from .segment import SEGMENTERS, Segmenter
from .severity import ESTIMATORS, LevelEstimator, mask_descriptors
from .describe import Describer
from .recommend import Recommender, georecord
from .scales import esgario_level


class Pipeline:
    def __init__(self, f1: Segmenter, f2: LevelEstimator, f3: Describer | None = None,
                 f4: Recommender | None = None, tag: str = ""):
        self.f1, self.f2 = f1, f2
        self.f3, self.f4 = f3 or Describer(), f4 or Recommender()
        self.tag = tag

    @property
    def config(self) -> str:
        return self.tag or f"{self.f1.name}+{self.f2.name}"

    @classmethod
    def build(cls, f1: str, f2: str, **kw):
        return cls(SEGMENTERS[f1](), ESTIMATORS[f2](), **kw)

    def fit(self, samples, rng=None):
        """Entrena F1 con las máscaras y F2 con los descriptores de las máscaras predichas por F1."""
        rng = rng or np.random.default_rng(0)
        if self.f1.trainable:
            self.f1.fit([s.image for s in samples], [s.labels for s in samples], rng)
        if self.f2.trainable:
            descs = [mask_descriptors(self.f1.predict(s.image)) for s in samples]
            self.f2.fit(descs, [s.level for s in samples])
        return self

    def severity(self, img: np.ndarray):
        lab = self.f1.predict(img)
        d = mask_descriptors(lab)
        return lab, d, self.f2.predict(d)

    def diagnose(self, img: np.ndarray, lat=None, lon=None, parcel_id=None) -> dict:
        t0 = time.perf_counter()
        lab, d, level = self.severity(img)
        t1 = time.perf_counter()
        text = self.f3.describe(lab, d, level)
        cat, rec = self.f4.recommend(level)
        t2 = time.perf_counter()
        out = {"config": self.config, "pct": d["pct"], "level": level, "level_esgario": int(esgario_level(d["pct"])),
               "n_lesions": d["n_lesions"], "description": text, "category": cat, "recommendation": rec,
               "latency_f1f2_ms": 1000 * (t1 - t0), "latency_total_ms": 1000 * (t2 - t0), "labels": lab}
        out["record"] = georecord(out, lat, lon, parcel_id)
        return out
