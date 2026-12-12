"""E5: confirmación de S1, S2 y la línea base con 10 semillas nuevas (100–109)."""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from cafemmf.experiments import confirm_seed

R = os.environ.get("CAFEMMF_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results"))
s = json.load(open(os.path.join(R, "summary.json"), encoding="utf-8"))
configs = list(dict.fromkeys([s["S1"], s["S2"], s["single_metric"], "HSV+Regla"]))
rows = []
for seed in range(100, 110):
    rows += confirm_seed(seed, configs)
pd.DataFrame(rows).to_json(os.path.join(R, "e5_confirmation_raw.json"), orient="records")
print("ok")
