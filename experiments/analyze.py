"""Análisis de resultados: tablas, pruebas estadísticas, selección MODM-MCDM (E4) y pipeline completo (E5)."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

from cafemmf.mcdm import nondominated, ahp_weights, METHODS, kendall_w, cri, rank_stability, consensus_ranking
from cafemmf.mcdm.consensus import rank_matrix
from cafemmf.metrics import weighted_kappa, f1_macro, bootstrap_ci
from cafemmf.stats import wilcoxon_paired, holm, friedman, nemenyi_cd

R = os.environ.get("CAFEMMF_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results"))
CRIT = ["kappa_src", "kappa_tgt", "f1_tgt", "drop", "latency_ms", "size_kb"]
CRIT_LABEL = ["κw fuente", "κw objetivo", "F1 macro objetivo", "Caída entre dominios", "Latencia (ms)", "Tamaño (KB)"]
BENEFIT = np.array([True, True, True, False, False, False])
BASELINE = "HSV+Regla"

# Matrices de comparación por pares (escala de Saaty) para los dos escenarios de decisión.
# Orden: κw fuente, κw objetivo, F1 objetivo, caída, latencia, tamaño.
AHP = {
    "S1 · rendimiento": [
        [1,   1/5, 1/3, 1/2, 2,   3],
        [5,   1,   2,   3,   5,   7],
        [3,   1/2, 1,   2,   4,   5],
        [2,   1/3, 1/2, 1,   3,   4],
        [1/2, 1/5, 1/4, 1/3, 1,   2],
        [1/3, 1/7, 1/5, 1/4, 1/2, 1]],
    "S2 · robustez": [
        [1,   1/3, 1/2, 1/5, 1/4, 1/2],
        [3,   1,   2,   1/2, 1,   2],
        [2,   1/2, 1,   1/3, 1/2, 1],
        [5,   2,   3,   1,   2,   4],
        [4,   1,   2,   1/2, 1,   3],
        [2,   1/2, 1,   1/4, 1/3, 1]],
}


def ms(x):
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}"


def main():
    raw = pd.read_json(os.path.join(R, "e2_configs_raw.json"))
    curve = pd.read_csv(os.path.join(R, "e3_curve_raw.csv"))
    e1 = json.load(open(os.path.join(R, "e1_dataset.json")))
    seeds = sorted(raw.seed.unique())
    out = {"n_seeds": len(seeds)}

    # ---------------- E1: banco de pruebas
    out["e1"] = {k: int(np.mean([d[k] for d in e1])) for k in e1[0] if k.startswith("n_")}
    out["e1"]["pct_mean"] = {k[9:]: round(float(np.mean([d[k] for d in e1])), 2) for k in e1[0] if k.startswith("pct_mean_")}

    # ---------------- E2: tabla de configuraciones
    agg = raw.groupby("config").agg({c: ["mean", "std"] for c in CRIT + ["f1_src", "mae_pct_tgt", "f3_factual_tgt"]})
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    meta = raw.groupby("config")[["f1", "f2", "adapt"]].first()
    agg = meta.join(agg).reset_index()
    order = {n: i for i, n in enumerate(["HSV", "KMeans", "QDA", "GBoost", "Regla", "LogReg", "GBNivel"])}
    agg = agg.sort_values(["f1", "f2", "adapt"], key=lambda s: s.map(order) if s.name in ("f1", "f2") else s).reset_index(drop=True)
    agg.to_csv(os.path.join(R, "e2_configs_summary.csv"), index=False)

    # Adaptación frente a no adaptación (Wilcoxon por semilla, Holm)
    tests = []
    for _, r in agg[agg.adapt > 0].iterrows():
        base = f"{r.f1}+{r.f2}"
        a = raw[raw.config == r.config].sort_values("seed").kappa_tgt.values
        b = raw[raw.config == base].sort_values("seed").kappa_tgt.values
        st, p = wilcoxon_paired(a, b)
        tests.append(dict(config=r.config, base=base, delta=float(np.mean(a - b)), W=st, p=p))
    t = pd.DataFrame(tests)
    t["p_holm"] = holm(t.p.values)
    t.to_csv(os.path.join(R, "e2_adaptation_tests.csv"), index=False)
    out["e2_tests"] = t.round(5).to_dict("records")

    # Friedman entre los candidatos de F1 (F2 = regla, sin adaptación)
    piv = raw[(raw.f2 == "Regla") & (raw.adapt == 0)].pivot(index="seed", columns="f1", values="kappa_tgt")[["HSV", "KMeans", "QDA", "GBoost"]]
    st, p, ranks = friedman(piv.values)
    out["e2_friedman"] = dict(chi2=st, p=p, ranks=dict(zip(piv.columns, ranks.round(2))), cd=nemenyi_cd(4, len(piv)))
    piv2 = raw[(raw.f2 == "Regla") & (raw.f1.isin(["QDA", "GBoost"]))].copy()

    # ---------------- E3: curva de adaptación
    c = curve.copy()
    c["n"] = c["n"].astype(str)
    refk = c[c.n == "ref"].set_index(["seed", "f1"]).kappa_tgt
    c["recovery"] = c.apply(lambda r: r.kappa_tgt / refk[(r.seed, r.f1)], axis=1)
    cs = c.groupby(["f1", "n"]).agg(kappa_mean=("kappa_tgt", "mean"), kappa_sd=("kappa_tgt", "std"),
                                     rec_mean=("recovery", "mean"), rec_sd=("recovery", "std"),
                                     mae_mean=("mae_pct_tgt", "mean"), ksrc=("kappa_src", "mean")).reset_index()
    cs.to_csv(os.path.join(R, "e3_curve_summary.csv"), index=False)
    e3 = {}
    for f1 in ("QDA", "GBoost"):
        sub = cs[cs.f1 == f1].set_index("n")
        ns = sorted([n for n in sub.index if n != "ref"], key=int)
        n90 = next((int(n) for n in ns if sub.loc[n, "rec_mean"] >= 0.90), None)
        k0 = c[(c.f1 == f1) & (c.n == "0")].sort_values("seed")
        st, p = wilcoxon_paired(k0.kappa_src.values, k0.kappa_tgt.values)
        e3[f1] = dict(n90=n90, drop_p=p, k_src=float(k0.kappa_src.mean()), k0=float(k0.kappa_tgt.mean()),
                      kref=float(sub.loc["ref", "kappa_mean"]),
                      curve={n: [round(float(sub.loc[n, "kappa_mean"]), 3), round(float(sub.loc[n, "rec_mean"]), 3)]
                             for n in ns + ["ref"]})
    out["e3"] = e3

    # ---------------- E4: selección MODM-MCDM
    X = agg[[f"{k}_mean" for k in CRIT]].values.copy()
    # Latencia y tamaño abarcan más de dos órdenes de magnitud: se transforman con log10(1 + x).
    X[:, 4:] = np.log10(1.0 + X[:, 4:])
    names = agg.config.values
    pareto = nondominated(X, BENEFIT)
    out["e4_pareto"] = names[pareto].tolist()
    Xp, Np = X[pareto], names[pareto]
    e4 = {}
    rank_tables = {}
    for scen, P in AHP.items():
        w, lam, ci, crr = ahp_weights(P)
        Rk = rank_matrix(Xp, w, BENEFIT)
        cons = consensus_ranking(Rk)
        best = int(np.argmin(cons))
        first_counts = (Rk == Rk.min(1, keepdims=True))[:, best].sum()
        stab_top, stab_rho = rank_stability(Xp, w, BENEFIT, delta=0.10, n_runs=500, seed=0)
        e4[scen] = dict(weights=dict(zip(CRIT_LABEL, w.round(3))), lambda_max=lam, CI=ci, CR=crr,
                        W=kendall_w(Rk), selected=str(Np[best]), first_in=int(first_counts), n_methods=len(METHODS),
                        cri_selected=float(cri(Rk)[best]), stability_top=stab_top, stability_rho=stab_rho)
        rank_tables[scen] = pd.DataFrame(Rk.T, index=Np, columns=list(METHODS)).assign(Consenso=cons).sort_values("Consenso")
        rank_tables[scen].to_csv(os.path.join(R, f"e4_ranks_{scen.split(' ')[0]}.csv"))
    out["e4"] = e4

    # ---------------- E5: pipeline completo con semillas nuevas (confirmación independiente de la selección)
    s1, s2 = e4["S1 · rendimiento"]["selected"], e4["S2 · robustez"]["selected"]
    out["S1"], out["S2"] = s1, s2
    # Elección por una sola métrica (máximo κw objetivo), como comparación con el protocolo.
    single = str(agg.loc[agg.kappa_tgt_mean.idxmax(), "config"])
    out["single_metric"] = single
    cpath = os.path.join(R, "e5_confirmation_raw.json")
    if os.path.exists(cpath):
        cf = pd.read_json(cpath)
        e5, per = {}, {}
        for name, sub in cf.groupby("config"):
            sub = sub.sort_values("seed")
            per[name] = sub.kappa.values
            true = np.concatenate([np.array(t) for t in sub.true]); pred = np.concatenate([np.array(p) for p in sub.pred])
            lo, hi = bootstrap_ci(weighted_kappa, true, pred, n_boot=1000, seed=0)
            e5[name] = dict(kappa=ms(sub.kappa), f1=ms(sub.f1), kappa_cat=ms(sub.kappa_cat), f3=ms(sub.f3_factual),
                            lat=ms(sub.latency_total_ms), kappa_pooled=weighted_kappa(true, pred), ci=[lo, hi],
                            kappa_mean=float(sub.kappa.mean()))
        comps = []
        seen = set()
        for a, b in [(s1, BASELINE), (s2, BASELINE), (single, BASELINE), (single, s1), (s1, s2)]:
            if a == b or a not in per or b not in per or (a, b) in seen:
                continue
            seen.add((a, b))
            st, p = wilcoxon_paired(per[a], per[b])
            comps.append(dict(a=a, b=b, delta=float(np.mean(per[a] - per[b])), W=st, p=p))
        for cc, q in zip(comps, holm([cc["p"] for cc in comps])):
            cc["p_holm"] = float(q)
        out["e5"], out["e5_tests"] = e5, comps

    with open(os.path.join(R, "summary.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
