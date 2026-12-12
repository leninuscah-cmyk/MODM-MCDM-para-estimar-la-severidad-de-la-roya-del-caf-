"""Experimentos del artículo.

E1  Caracterización del banco de pruebas y concordancia del etiquetado por área.
E2  Desempeño de severidad por configuración F1 × F2 (fuente y objetivo), con y sin adaptación.
E3  Brecha entre dominios y curva de adaptación (0, 50, 100, 250, 500 imágenes del dominio objetivo).
E4  Selección MODM-MCDM: frontera de Pareto, AHP, siete métodos, consenso y estabilidad.
E5  Pipeline completo F1→F4 de las configuraciones seleccionadas frente a la línea base.
"""
from __future__ import annotations
import time
import numpy as np

from .synth import make_set
from .segment import HSVThreshold, KMeansColor, GaussianPixel, BoostedPixel
from .severity import ESTIMATORS, mask_descriptors
from .metrics import weighted_kappa, f1_macro
from .scales import oirsa_level

F1_NAMES = ["HSV", "KMeans", "QDA", "GBoost"]
F2_NAMES = ["Regla", "LogReg", "GBNivel"]
CURVE_N = [0, 50, 100, 250, 500]
ADAPT_N = 250
SIZES = dict(src_train=300, src_test=150, tgt_pool=500, tgt_test=150)


def config_list():
    out = []
    for f1 in F1_NAMES:
        for f2 in F2_NAMES:
            for n in (0, ADAPT_N):
                if n and f1 in ("HSV", "KMeans") and f2 == "Regla":
                    continue                    # nada que adaptar
                out.append((f1, f2, n))
    return out


def _new_f1(name, seed):
    return {"HSV": HSVThreshold, "KMeans": lambda: KMeansColor(seed=seed), "QDA": GaussianPixel,
            "GBoost": lambda: BoostedPixel(seed=seed)}[name]()


def run_seed(seed: int, log=print):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    data = {k: make_set(rng, n, "source" if k.startswith("src") else "target") for k, n in SIZES.items()}
    gt = {k: [mask_descriptors(s.labels) for s in v] for k, v in data.items()}
    lv = {k: np.array([s.level for s in v]) for k, v in data.items()}
    log(f"[semilla {seed}] datos generados en {time.time() - t0:.1f} s")

    # --- F1: modelos y predicciones en caché -----------------------------------------
    models = {}
    for name in ("HSV", "KMeans"):
        models[(name, 0)] = _new_f1(name, seed)
    for name in ("QDA", "GBoost"):
        for n in CURVE_N:
            m = _new_f1(name, seed)
            tr = data["src_train"] + data["tgt_pool"][:n]
            models[(name, n)] = m.fit([s.image for s in tr], [s.labels for s in tr], np.random.default_rng(seed))
        m = _new_f1(name, seed)
        tr = data["tgt_pool"]
        models[(name, "ref")] = m.fit([s.image for s in tr], [s.labels for s in tr], np.random.default_rng(seed))
    cache = {}

    def descs(key, split, upto=None):
        ck = (key, split, upto)
        if ck not in cache:
            items = data[split][:upto] if upto else data[split]
            cache[ck] = [mask_descriptors(models[key].predict(s.image)) for s in items]
        return cache[ck]

    # --- E3: curva de adaptación (F2 = regla, aísla el efecto sobre F1) -----------------
    curve = []
    for name in ("QDA", "GBoost"):
        for n in CURVE_N + ["ref"]:
            d = descs((name, n), "tgt_test")
            pred = oirsa_level([x["pct"] for x in d])
            ds = descs((name, n), "src_test") if n != "ref" else None
            curve.append(dict(seed=seed, f1=name, n=n,
                              kappa_tgt=weighted_kappa(lv["tgt_test"], pred),
                              kappa_src=weighted_kappa(lv["src_test"], oirsa_level([x["pct"] for x in ds])) if ds else np.nan,
                              mae_pct_tgt=float(np.mean([abs(a["pct"] - b["pct"]) for a, b in zip(d, gt["tgt_test"])]))))

    # --- E2: configuraciones F1 × F2 × adaptación ---------------------------------------
    rows = []
    for f1, f2, n in config_list():
        key = (f1, n) if f1 in ("QDA", "GBoost") else (f1, 0)
        est = ESTIMATORS[f2]()
        if est.trainable:
            tr_d = descs(key, "src_train") + (descs(key, "tgt_pool", n) if n else [])
            tr_y = np.concatenate([lv["src_train"], lv["tgt_pool"][:n]]) if n else lv["src_train"]
            est.fit(tr_d, tr_y)
        res = dict(seed=seed, f1=f1, f2=f2, adapt=n, config=f"{f1}+{f2}" + (f"+A{n}" if n else ""))
        for split, tag in (("src_test", "src"), ("tgt_test", "tgt")):
            d = descs(key, split)
            pred = np.array([est.predict(x) for x in d])
            res[f"kappa_{tag}"] = weighted_kappa(lv[split], pred)
            res[f"f1_{tag}"] = f1_macro(lv[split], pred)
            res[f"mae_pct_{tag}"] = float(np.mean([abs(a["pct"] - b["pct"]) for a, b in zip(d, gt[split])]))
            if tag == "tgt":
                res["pred_tgt"] = pred.tolist()
                # Exactitud factual de la descripción F3: cobertura declarada dentro de ±5 puntos porcentuales
                ok = [abs(a["pct"] - b["pct"]) <= 5 for a, b in zip(d, gt[split])]
                res["f3_factual_tgt"] = float(np.mean(ok))
        res["drop"] = res["kappa_src"] - res["kappa_tgt"]
        imgs = [s.image for s in data["tgt_test"][:30]]
        t = time.perf_counter()
        for im in imgs:
            est.predict(mask_descriptors(models[key].predict(im)))
        res["latency_ms"] = 1000 * (time.perf_counter() - t) / len(imgs)
        res["size_kb"] = models[key].size_kb() + est.size_kb()
        rows.append(res)

    e1 = dict(seed=seed,
              **{f"n_{k}": len(v) for k, v in data.items()},
              **{f"pct_mean_{k}": float(np.mean([g["pct"] for g in v])) for k, v in gt.items()},
              levels_tgt_test=np.bincount(lv["tgt_test"], minlength=5).tolist(),
              true_tgt=lv["tgt_test"].tolist())
    log(f"[semilla {seed}] completada en {time.time() - t0:.1f} s")
    return rows, curve, e1


def confirm_seed(seed: int, configs: list[str], log=print):
    """E5: confirmación con datos nuevos (semillas no usadas en la selección) del pipeline completo
    F1→F4 de las configuraciones indicadas. Devuelve una fila por configuración."""
    from .describe import Describer
    from .recommend import Recommender
    t0 = time.time()
    rng = np.random.default_rng(seed)
    data = {k: make_set(rng, n, "source" if k.startswith("src") else "target")
            for k, n in SIZES.items() if k != "src_test"}
    gt = [mask_descriptors(s.labels) for s in data["tgt_test"]]
    y = np.array([s.level for s in data["tgt_test"]])
    rows = []
    for name in configs:
        parts = name.split("+")
        f1n, f2n, n = parts[0], parts[1], (int(parts[2][1:]) if len(parts) > 2 else 0)
        f1 = _new_f1(f1n, seed)
        if f1.trainable:
            tr = data["src_train"] + data["tgt_pool"][:n]
            f1.fit([s.image for s in tr], [s.labels for s in tr], np.random.default_rng(seed))
        est = ESTIMATORS[f2n]()
        if est.trainable:
            tr = data["src_train"] + data["tgt_pool"][:n]
            est.fit([mask_descriptors(f1.predict(s.image)) for s in tr], [s.level for s in tr])
        f3, f4 = Describer(), Recommender()
        pred, cats, fact, lat = [], [], [], []
        for s, g in zip(data["tgt_test"], gt):
            t = time.perf_counter()
            lab = f1.predict(s.image); d = mask_descriptors(lab); lvl = est.predict(d)
            f3.describe(lab, d, lvl); cat, _ = f4.recommend(lvl)
            lat.append(1000 * (time.perf_counter() - t))
            pred.append(lvl); cats.append(cat); fact.append(abs(d["pct"] - g["pct"]) <= 5)
        true_cat = [Recommender().recommend(v)[0] for v in y]
        rows.append(dict(seed=seed, config=name, kappa=weighted_kappa(y, pred), f1=f1_macro(y, pred),
                         kappa_cat=weighted_kappa(true_cat, cats), f3_factual=float(np.mean(fact)),
                         latency_total_ms=float(np.median(lat)), pred=list(map(int, pred)), true=y.tolist()))
    log(f"[confirmación {seed}] {time.time() - t0:.1f} s")
    return rows
