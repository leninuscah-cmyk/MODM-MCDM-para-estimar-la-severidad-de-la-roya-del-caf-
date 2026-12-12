# cafe-mmf · Diagnóstico de severidad de la roya del café con selección MODM-MCDM

Framework multimodal de cuatro fases (**F1** segmentación → **F2** severidad → **F3** descripción → **F4** recomendación con registro georreferenciado) para estimar la severidad de la roya del café (*Hemileia vastatrix*), y protocolo híbrido **MODM-MCDM** que selecciona la configuración del pipeline considerando concordancia, robustez entre dominios, latencia y tamaño.

El repositorio contiene el código, las pruebas, los resultados y las figuras del artículo *Framework multimodal con selección robusta MODM-MCDM para estimar la severidad de la roya del café bajo cambio de dominio*.

![Arquitectura](figures/fig1_arquitectura.png)

## Resultados principales

Banco de pruebas sintético con verdad de terreno a nivel de píxel y cambio de dominio **laboratorio → campo**; 22 configuraciones evaluadas con 10 semillas y confirmación con 10 semillas nuevas.

| Resultado | Valor |
|---|---|
| κw laboratorio → campo sin adaptación (F2 = regla) | 1,000 → 0,145 (QDA); 1,000 → 0,398 (gradient boosting) |
| Imágenes de campo para recuperar ≥ 90 % del desempeño de referencia | 50 (ambos segmentadores entrenables) |
| Configuraciones no dominadas (Pareto) | 13 de 22 |
| Configuración seleccionada en ambos escenarios (S1 = S2) | QDA+LogReg+A250: primera en 7/7 y 7/7 métodos; conserva el primer lugar en el 100,0 % de perturbaciones de ±10 % en los pesos |
| Elección por una sola métrica (máximo κw en campo) | GBoost+LogReg+A250 |
| κw en campo, confirmación con 10 semillas nuevas | seleccionada 0,906 ± 0,019 · máximo κw 0,926 ± 0,024 · línea base 0,152 ± 0,048 |
| Latencia F1–F4 por imagen (mediana) | seleccionada 2,496 ms · máximo κw 42,126 ms |

![Curva de adaptación](figures/fig3_adaptation_curve.png)

![Espacio de decisión](figures/fig4_decision_space.png)

## Aplicación web

`python -m cafemmf serve` abre una aplicación que diagnostica una hoja (de ejemplo o una fotografía propia) con la configuración elegida y muestra la segmentación de F1, el nivel OIRSA de F2, la descripción de F3, la recomendación de F4 y el registro GeoJSON de la parcela. La pestaña *Selección MODM-MCDM* presenta los rankings de los siete métodos en cada escenario.

![Aplicación web: diagnóstico](docs/app_diagnostico.png)

![Aplicación web: selección MODM-MCDM](docs/app_seleccion.png)

## Instalación

```bash
git clone <url-del-repositorio> cafe-mmf
cd cafe-mmf
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

```bash
# Hojas de ejemplo (laboratorio y campo, niveles 0–4)
python -m cafemmf demo --out ejemplos

# Diagnóstico de una hoja con la configuración seleccionada (S1), con registro GeoJSON de la parcela
python -m cafemmf diagnose ejemplos/hoja_campo_nivel3.png --config S1 \
       --lat -5.7092 --lon -78.8072 --parcel SI-JAEN-014

# Resumen de la selección MODM-MCDM
python -m cafemmf select

# Aplicación web en http://127.0.0.1:8000
python -m cafemmf serve
```

## Reproducir los experimentos

```bash
python experiments/run_all.py       # E1–E4: 10 semillas, 22 configuraciones y curva de adaptación
python experiments/analyze.py       # tablas, pruebas estadísticas y selección MODM-MCDM
python experiments/run_confirm.py   # E5: confirmación con 10 semillas nuevas
python experiments/analyze.py       # incorpora la confirmación a results/summary.json
python experiments/make_figures.py  # figuras
python -m pytest -q                 # 19 pruebas
```

## Estructura

```
cafemmf/
  synth.py        generador de hojas con roya (dominios laboratorio y campo) y verdad de terreno
  segment.py      F1: HSV, k-means, QDA y gradient boosting por píxel
  severity.py     F2: regla OIRSA, regresión logística y gradient boosting
  describe.py     F3: descripción verificable (interfaz para un VLM)
  recommend.py    F4: matriz de manejo y registro GeoJSON (interfaz para un LLM)
  pipeline.py     cascada F1 → F4
  metrics.py      kappa ponderado, F1 macro, bootstrap
  stats.py        Wilcoxon, Holm, Friedman, Nemenyi
  mcdm/           Pareto, AHP, 7 métodos MCDM, consenso y estabilidad
  experiments.py  experimentos E1–E5
  cli.py · webapp.py
experiments/      scripts de ejecución, análisis y figuras
results/          resultados en CSV y JSON
figures/          figuras del artículo
tests/            pruebas (pytest)
```

## Escalas de severidad

| Nivel | OIRSA (% del área foliar) | Categoría de manejo (F4) |
|---|---|---|
| 0 | sana | Monitoreo |
| 1 | hasta 5 % | Prácticas culturales |
| 2 | 5–20 % | Control preventivo |
| 3 | 20–50 % | Control curativo |
| 4 | más de 50 % | Control curativo con poda o renovación |

## Licencia

MIT. Ver [LICENSE](LICENSE).
