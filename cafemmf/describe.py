"""Fase F3: descripción textual de la hoja a partir de la evidencia visual de F1–F2.

Genera una descripción verificable (número de lesiones, cobertura, ubicación y nivel). La
interfaz `Describer` permite sustituir este módulo por un modelo de visión-lenguaje.
"""
from __future__ import annotations
import numpy as np
from .scales import OIRSA_NAMES, oirsa_level


def _zone(lab_map, centroids):
    if not centroids:
        return "sin lesiones visibles"
    ys, xs = np.nonzero(lab_map > 0)
    cy, cx = ys.mean(), xs.mean()
    c = np.asarray(centroids)
    r = np.hypot(c[:, 0] - cx, c[:, 1] - cy)
    rmax = np.hypot(ys - cy, xs - cx).max() + 1e-6
    frac_edge = float((r > 0.6 * rmax).mean())
    if frac_edge > 0.6:
        return "concentradas hacia el borde de la lámina"
    if frac_edge < 0.3:
        return "concentradas en la zona central de la lámina"
    return "distribuidas en toda la lámina"


class Describer:
    name = "Plantilla"

    def describe(self, lab_map, desc: dict, level: int) -> str:
        n, pct = desc["n_lesions"], desc["pct"]
        if level == 0 or n == 0:
            return "Hoja sin síntomas visibles de roya; no se detectan pústulas ni manchas cloróticas."
        txt = (f"Hoja con {n} lesión{'es' if n != 1 else ''} de roya (pústulas anaranjadas con halo clorótico), "
               f"{_zone(lab_map, desc['centroids'])}, que cubren el {pct:.1f} % del área foliar segmentada. "
               f"Severidad OIRSA: nivel {OIRSA_NAMES[level]}.")
        seg_level = int(oirsa_level(pct))
        if seg_level != level:
            sentido = "subestima" if seg_level < level else "sobrestima"
            txt += (f" El área segmentada corresponde al nivel {seg_level}; F2 corrigió el nivel con los descriptores de la máscara, "
                    f"lo que indica que la segmentación {sentido} el área afectada.")
        return txt
