"""Construcción y entrenamiento de configuraciones por nombre (p. ej., «GBoost+LogReg+A250»)."""
from __future__ import annotations
import json, os, pickle
import numpy as np

from .pipeline import Pipeline
from .segment import SEGMENTERS, KMeansColor, BoostedPixel
from .severity import ESTIMATORS
from .synth import make_set

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = "HSV+Regla"


def selected_configs() -> dict:
    """Configuraciones S1 y S2 seleccionadas por el protocolo (results/summary.json)."""
    path = os.path.join(ROOT, "results", "summary.json")
    sel = {"Línea base": BASELINE}
    if os.path.exists(path):
        s = json.load(open(path, encoding="utf-8"))
        if s["S1"] == s["S2"]:
            sel = {"Seleccionada (S1 = S2)": s["S1"]}
        else:
            sel = {"S1 · rendimiento": s["S1"], "S2 · robustez": s["S2"]}
        if s.get("single_metric") and s["single_metric"] not in sel.values():
            sel["Máxima κw (una métrica)"] = s["single_metric"]
        sel["Línea base"] = BASELINE
    return sel


def resolve(name: str) -> str:
    """Admite el nombre de una configuración, una etiqueta de selected_configs o los alias S1, S2, max y base."""
    sel = selected_configs()
    if name in sel:
        return sel[name]
    path = os.path.join(ROOT, "results", "summary.json")
    s = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    alias = {"S1": s.get("S1"), "S2": s.get("S2"), "max": s.get("single_metric"), "base": BASELINE}
    return alias.get(name) or name


def parse(name: str):
    parts = name.split("+")
    adapt = int(parts[2][1:]) if len(parts) > 2 else 0
    return parts[0], parts[1], adapt


def build(name: str, seed: int = 0, n_source: int = 300) -> Pipeline:
    """Entrena la configuración con el banco sintético: dominio fuente más `adapt` imágenes del objetivo."""
    f1n, f2n, adapt = parse(name)
    rng = np.random.default_rng(seed)
    f1 = {"KMeans": lambda: KMeansColor(seed=seed), "GBoost": lambda: BoostedPixel(seed=seed)}.get(f1n, SEGMENTERS[f1n])()
    p = Pipeline(f1, ESTIMATORS[f2n](), tag=name)
    train = make_set(rng, n_source, "source") + (make_set(rng, adapt, "target") if adapt else [])
    return p.fit(train, np.random.default_rng(seed))


def load_or_build(name: str, cache_dir: str | None = None) -> Pipeline:
    cache_dir = cache_dir or os.path.join(ROOT, "models")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, name.replace("+", "_") + ".pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    p = build(name)
    with open(path, "wb") as f:
        pickle.dump(p, f)
    return p
