"""Ejecuta los experimentos E1–E5 con 10 semillas y guarda resultados en results/."""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

from cafemmf.experiments import run_seed

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
SEEDS = list(range(int(os.environ.get("N_SEEDS", 10))))


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, curve, e1 = [], [], []
    t = time.time()
    for s in SEEDS:
        r, c, e = run_seed(s)
        rows += r; curve += c; e1.append(e)
        pd.DataFrame(rows).to_json(os.path.join(OUT, "e2_configs_raw.json"), orient="records")
    pd.DataFrame(rows).to_json(os.path.join(OUT, "e2_configs_raw.json"), orient="records")
    pd.DataFrame(curve).to_csv(os.path.join(OUT, "e3_curve_raw.csv"), index=False)
    with open(os.path.join(OUT, "e1_dataset.json"), "w") as f:
        json.dump(e1, f)
    print(f"Total: {time.time() - t:.1f} s")


if __name__ == "__main__":
    main()
