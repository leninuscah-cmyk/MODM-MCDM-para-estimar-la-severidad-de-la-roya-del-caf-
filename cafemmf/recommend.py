"""Fase F4: recomendación agronómica a partir de una matriz de referencia de manejo.

La matriz asigna a cada nivel de severidad OIRSA una de cinco categorías ordenadas de
manejo. La interfaz `Recommender` permite sustituir el redactor por un modelo de lenguaje
con recuperación aumentada; la categoría de manejo sirve de referencia verificable.
"""
from __future__ import annotations
import json
from datetime import datetime, timezone

CATEGORIES = ("Monitoreo", "Prácticas culturales", "Control preventivo", "Control curativo",
              "Control curativo con poda o renovación")
LEVEL_TO_CATEGORY = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
TEXT = {
    0: "Mantener el monitoreo periódico de la parcela y registrar la inspección.",
    1: "Reforzar las prácticas culturales: regulación de sombra, control de malezas, nutrición balanceada y "
       "eliminación de hojas afectadas; repetir la inspección en dos semanas.",
    2: "Aplicar un programa de control preventivo según la recomendación técnica local y aumentar la frecuencia "
       "de monitoreo en las plantas vecinas.",
    3: "Aplicar control curativo en el foco detectado, priorizar las plantas con mayor afectación y verificar la "
       "respuesta en la siguiente inspección.",
    4: "Aplicar control curativo y evaluar la poda o la renovación de las plantas con defoliación severa; "
       "notificar el foco a la cooperativa.",
}


class Recommender:
    name = "Matriz"

    def recommend(self, level: int) -> tuple[int, str]:
        cat = LEVEL_TO_CATEGORY[int(level)]
        return cat, f"{CATEGORIES[cat]}. {TEXT[cat]}"


def georecord(result: dict, lat: float | None, lon: float | None, parcel_id: str | None) -> str:
    """Registro trazable del diagnóstico para la parcela (formato GeoJSON)."""
    feat = {
        "type": "Feature",
        "geometry": None if lat is None or lon is None else {"type": "Point", "coordinates": [lon, lat]},
        "properties": {
            "parcela": parcel_id,
            "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "porcentaje_afectado": round(result["pct"], 2),
            "nivel_oirsa": result["level"],
            "categoria_manejo": CATEGORIES[result["category"]],
            "configuracion": result["config"],
        },
    }
    return json.dumps(feat, ensure_ascii=False, indent=2)
