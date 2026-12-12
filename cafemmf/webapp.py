"""Aplicación web (Flask) para diagnosticar hojas y revisar la selección MODM-MCDM."""
from __future__ import annotations
import base64, json, os
import numpy as np
import cv2
from flask import Flask, request, render_template_string

from .configs import selected_configs, load_or_build, ROOT
from .synth import make_leaf
from .scales import OIRSA_NAMES, ESGARIO_NAMES
from .recommend import CATEGORIES

CSS = """
:root{--bg:#f6f3ec;--card:#fffdf8;--ink:#1f2a1f;--muted:#5d6b5d;--line:#e3ddcf;--green:#2f6b3a;--rust:#c4561f;--accent:#e9e2d0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Inter","DejaVu Sans",Arial,sans-serif}
header{background:#1f3d26;color:#f6f3ec;padding:14px 28px;display:flex;align-items:center;gap:24px}
header b{font-size:17px;letter-spacing:.2px}header nav a{color:#cfe3cf;text-decoration:none;margin-right:18px;font-size:14px}
header nav a.on{color:#fff;border-bottom:2px solid #e3a35b;padding-bottom:3px}
main{max-width:1180px;margin:22px auto;padding:0 20px}
.grid{display:grid;grid-template-columns:330px 1fr;gap:20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px}
h2{font-size:16px;margin:0 0 12px}h3{font-size:14px;margin:16px 0 6px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px}
label{display:block;font-size:13px;color:var(--muted);margin:10px 0 4px}
select,input{width:100%;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:#fff;font:inherit}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:8px}
button{margin-top:16px;width:100%;padding:10px;border:0;border-radius:8px;background:var(--green);color:#fff;font-weight:600;font-size:15px;cursor:pointer}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:14px}.imgs figure{margin:0}.imgs img{width:100%;border-radius:10px;image-rendering:pixelated;border:1px solid var(--line)}
figcaption{font-size:12px;color:var(--muted);margin-top:4px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:14px 0}
.kpi{background:var(--accent);border-radius:10px;padding:10px 12px}.kpi .lvl{display:inline-block;color:#fff;font-size:15px;margin-top:4px}.kpi span{display:block;font-size:12px;color:var(--muted)}.kpi b{font-size:22px}
.lvl{display:inline-block;padding:2px 10px;border-radius:99px;color:#fff;font-weight:600;font-size:13px}
.box{background:#fbf8f1;border-left:4px solid var(--green);padding:10px 12px;border-radius:6px;margin:6px 0}
.box.rec{border-color:var(--rust)}pre{background:#1f2a1f;color:#d9ead9;padding:12px;border-radius:8px;font-size:12px;overflow:auto}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:center}
th{background:#efe9db;font-weight:600}td:first-child,th:first-child{text-align:left}tr.sel td{background:#e7f1e4;font-weight:600}
.legend{font-size:12px;color:var(--muted)}.pill{display:inline-block;background:#efe9db;border-radius:99px;padding:2px 10px;margin:2px;font-size:12px}
.figs img{width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
"""
LVL_COL = ["#2f6b3a", "#8a9a2b", "#d08c1f", "#c4561f", "#8e2a14"]

BASE = """<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Roya del café · diagnóstico multimodal</title><style>{{css|safe}}</style></head><body>
<header><b>☕ Roya del café · framework multimodal F1–F4</b><nav>
<a href="/" class="{{'on' if page=='diag'}}">Diagnóstico</a><a href="/seleccion" class="{{'on' if page=='sel'}}">Selección MODM-MCDM</a></nav></header>
<main>{{body|safe}}</main></body></html>"""

DIAG = """
<div class="grid"><form class="card" method="post" enctype="multipart/form-data">
<h2>Entrada</h2>
<label>Configuración del pipeline</label><select name="config">{% for k,v in configs.items() %}<option value="{{k}}" {{'selected' if k==form.config}}>{{k}} — {{v}}</option>{% endfor %}</select>
<h3>Hoja de ejemplo</h3>
<div class="row2"><div><label>Dominio</label><select name="domain"><option value="target" {{'selected' if form.domain=='target'}}>Campo (teléfono)</option><option value="source" {{'selected' if form.domain=='source'}}>Laboratorio</option></select></div>
<div><label>Nivel real</label><select name="level">{% for l in range(5) %}<option value="{{l}}" {{'selected' if l==form.level}}>{{l}}</option>{% endfor %}</select></div></div>
<label>Semilla</label><input name="seed" type="number" value="{{form.seed}}">
<h3>…o una fotografía propia</h3><input type="file" name="photo" accept="image/*">
<h3>Registro de la parcela</h3><label>Código de parcela</label><input name="parcel" value="{{form.parcel}}">
<div class="row2"><div><label>Latitud</label><input name="lat" value="{{form.lat}}"></div><div><label>Longitud</label><input name="lon" value="{{form.lon}}"></div></div>
<button>Diagnosticar</button></form>
<section class="card">{% if r %}
<h2>Resultado · {{r.config}}</h2>
<div class="imgs"><figure><img src="{{img}}"><figcaption>Imagen de entrada{% if truth is not none %} · área afectada real {{'%.1f'|format(truth)}} %{% endif %}</figcaption></figure>
<figure><img src="{{ov}}"><figcaption>F1 · segmentación: hoja (verde) y área sintomática (naranja)</figcaption></figure></div>
<div class="kpis"><div class="kpi"><span>Área afectada</span><b>{{'%.1f'|format(r.pct)}} %</b></div>
<div class="kpi"><span>Nivel OIRSA (F2)</span><b><span class="lvl" style="background:{{lvlcol[r.level]}}">{{oirsa[r.level]}}</span></b></div>
<div class="kpi"><span>Escala de Esgario</span><b style="font-size:17px">{{esg[r.level_esgario]}}</b></div>
<div class="kpi"><span>Latencia F1–F2</span><b>{{'%.1f'|format(r.latency_f1f2_ms)}} ms</b></div></div>
<h3>F3 · descripción</h3><div class="box">{{r.description}}</div>
<h3>F4 · recomendación ({{cats[r.category]}})</h3><div class="box rec">{{r.recommendation}}</div>
<h3>Registro georreferenciado (GeoJSON)</h3><pre>{{r.record}}</pre>
{% else %}<h2>Resultado</h2><p class="legend">Seleccione una hoja de ejemplo o suba una fotografía y presione «Diagnosticar».</p>{% endif %}
</section></div>"""

SEL = """
<div class="card"><h2>Frontera de Pareto y selección por escenario</h2>
<p class="legend">{{pareto|length}} configuraciones no dominadas de {{n_cfg}} evaluadas con {{n_seeds}} semillas.
Rango 1 = mejor. La fila resaltada es la configuración seleccionada.</p>
{% for scen, tab in tables %}<h3>{{scen}} · CR del AHP = {{'%.3f'|format(e4[scen].CR)}} · W de Kendall = {{'%.3f'|format(e4[scen].W)}} · se mantiene primera en el {{'%.0f'|format(100*e4[scen].stability_top)}} % de las perturbaciones de ±10 %</h3>
<div>{% for c,w in e4[scen].weights.items() %}<span class="pill">{{c}}: {{'%.3f'|format(w)}}</span>{% endfor %}</div>
<table><tr><th>Configuración</th>{% for m in tab.columns %}<th>{{m}}</th>{% endfor %}</tr>
{% for name,row in tab.iterrows() %}<tr class="{{'sel' if name==e4[scen].selected}}"><td>{{name}}</td>{% for v in row %}<td>{{'%g'|format(v)}}</td>{% endfor %}</tr>{% endfor %}</table>
{% endfor %}</div>
<div class="card figs" style="margin-top:20px"><h2>Figuras de resultados</h2><div class="imgs">
{% for f, cap in figs %}<figure><img src="/static/{{f}}"><figcaption>{{cap}}</figcaption></figure>{% endfor %}</div></div>"""


def _b64(img_rgb, scale=3):
    big = cv2.resize(img_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def _overlay(img, lab):
    ov = img.copy()
    ov[lab == 1] = (0.55 * ov[lab == 1] + 0.45 * np.array([60, 170, 80])).astype(np.uint8)
    ov[lab == 2] = (0.35 * ov[lab == 2] + 0.65 * np.array([240, 120, 30])).astype(np.uint8)
    return ov


def create_app():
    import pandas as pd
    app = Flask(__name__, static_folder=os.path.join(ROOT, "figures"), static_url_path="/static")
    configs = selected_configs()
    cache = {}

    def page(body, name, **kw):
        return render_template_string(BASE, css=CSS, page=name, body=render_template_string(body, **kw))

    @app.route("/", methods=["GET", "POST"])
    def diag():
        f = request.form
        form = dict(config=f.get("config", next(iter(configs))), domain=f.get("domain", "target"),
                    level=int(f.get("level", 3)), seed=int(f.get("seed", 7)), parcel=f.get("parcel", "SI-JAEN-014"),
                    lat=f.get("lat", "-5.7092"), lon=f.get("lon", "-78.8072"))
        r = img = ov = truth = None
        if request.method == "POST":
            name = configs.get(form["config"], form["config"])
            if name not in cache:
                cache[name] = load_or_build(name)
                cache[name].diagnose(make_leaf(np.random.default_rng(0), 2, "target").image)  # calentamiento
            photo = request.files.get("photo")
            if photo and photo.filename:
                arr = cv2.imdecode(np.frombuffer(photo.read(), np.uint8), cv2.IMREAD_COLOR)
                x = cv2.resize(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB), (128, 128), interpolation=cv2.INTER_AREA)
            else:
                s = make_leaf(np.random.default_rng(form["seed"]), form["level"], form["domain"])
                x, truth = s.image, s.pct
            lat = float(form["lat"]) if form["lat"] else None
            lon = float(form["lon"]) if form["lon"] else None
            r = cache[name].diagnose(x, lat, lon, form["parcel"] or None)
            img, ov = _b64(x), _b64(_overlay(x, r["labels"]))
        return page(DIAG, "diag", configs=configs, form=form, r=r, img=img, ov=ov, truth=truth,
                    oirsa=OIRSA_NAMES, esg=ESGARIO_NAMES, cats=CATEGORIES, lvlcol=LVL_COL)

    @app.route("/seleccion")
    def sel():
        rdir = os.path.join(ROOT, "results")
        s = json.load(open(os.path.join(rdir, "summary.json"), encoding="utf-8"))
        tables = []
        for scen in s["e4"]:
            t = pd.read_csv(os.path.join(rdir, f"e4_ranks_{scen.split(' ')[0]}.csv"), index_col=0)
            tables.append((scen, t))
        n_cfg = len(pd.read_csv(os.path.join(rdir, "e2_configs_summary.csv")))
        caps = {"fig4_decision_space.png": "Espacio de decisión: concordancia en campo frente a latencia",
                "fig3_adaptation_curve.png": "Curva de adaptación al dominio de campo"}
        figs = [(f, caps[f]) for f in caps if os.path.exists(os.path.join(ROOT, "figures", f))]
        return page(SEL, "sel", tables=tables, e4=s["e4"], pareto=s["e4_pareto"], n_cfg=n_cfg, n_seeds=s["n_seeds"], figs=figs)

    return app
