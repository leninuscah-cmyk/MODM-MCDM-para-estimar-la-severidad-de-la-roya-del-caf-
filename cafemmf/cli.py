"""Interfaz de línea de comandos: python -m cafemmf <comando>."""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import cv2


def _read(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"No se pudo leer la imagen: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)


def cmd_demo(a):
    from .synth import make_leaf
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for dom in ("source", "target"):
        for lvl in range(5):
            s = make_leaf(rng, lvl, dom)
            fn = os.path.join(a.out, f"hoja_{'lab' if dom == 'source' else 'campo'}_nivel{lvl}.png")
            cv2.imwrite(fn, cv2.cvtColor(s.image, cv2.COLOR_RGB2BGR))
            print(f"{fn}  área afectada real = {s.pct:.2f} %  nivel OIRSA = {s.level}")


def cmd_diagnose(a):
    from .configs import resolve, load_or_build
    p = load_or_build(resolve(a.config))
    img = _read(a.image)
    p.diagnose(img)                       # calentamiento: la latencia reportada es la de una ejecución estable
    out = p.diagnose(img, a.lat, a.lon, a.parcel)
    out.pop("labels")
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if k != "record"},
                     ensure_ascii=False, indent=2))
    print(out["record"])


def cmd_select(a):
    path = os.path.join(a.results, "summary.json")
    s = json.load(open(path, encoding="utf-8"))
    print(f"Frontera de Pareto ({len(s['e4_pareto'])} de 22):", ", ".join(s["e4_pareto"]))
    for scen, r in s["e4"].items():
        print(f"\n{scen}: seleccionada {r['selected']}  (primera en {r['first_in']}/{r['n_methods']} métodos, "
              f"W de Kendall = {r['W']:.3f}, CR = {r['CR']:.3f}, estabilidad ±10 % = {r['stability_top']:.2%})")
    print(f"\nElección por una sola métrica (máximo κw en campo): {s['single_metric']}")
    if "e5" in s:
        print("\nConfirmación con 10 semillas nuevas (κw en campo):")
        for k, v in s["e5"].items():
            print(f"  {k:<22} κw = {v['kappa']}   latencia F1–F4 = {v['lat']} ms")


def cmd_serve(a):
    from .webapp import create_app
    create_app().run(host=a.host, port=a.port, debug=False)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cafemmf", description="Diagnóstico de severidad de roya del café (F1–F4) y selección MODM-MCDM.")
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("demo", help="genera hojas de ejemplo de laboratorio y de campo"); d.add_argument("--out", default="ejemplos"); d.add_argument("--seed", type=int, default=42); d.set_defaults(fn=cmd_demo)
    g = sp.add_parser("diagnose", help="diagnostica una imagen de hoja")
    g.add_argument("image"); g.add_argument("--config", default="S1", help="S1, S2, max (máxima κw), base o un nombre de configuración como QDA+LogReg+A250")
    g.add_argument("--lat", type=float); g.add_argument("--lon", type=float); g.add_argument("--parcel"); g.set_defaults(fn=cmd_diagnose)
    s = sp.add_parser("select", help="muestra la selección MODM-MCDM"); s.add_argument("--results", default="results"); s.set_defaults(fn=cmd_select)
    w = sp.add_parser("serve", help="inicia la aplicación web"); w.add_argument("--host", default="127.0.0.1"); w.add_argument("--port", type=int, default=8000); w.set_defaults(fn=cmd_serve)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
