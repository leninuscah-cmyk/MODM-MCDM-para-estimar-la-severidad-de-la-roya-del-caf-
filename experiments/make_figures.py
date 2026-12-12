"""Figuras del artículo a partir de results/."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

from cafemmf.synth import make_leaf

H = os.path.join(os.path.dirname(__file__), "..")
R = os.environ.get("CAFEMMF_RESULTS", os.path.join(H, "results"))
F = os.environ.get("CAFEMMF_FIGURES", os.path.join(H, "figures"))
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, MUTED, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "savefig.dpi": 300})


def fig_samples():
    rng = np.random.default_rng(2024)
    rows = {"Laboratorio (fuente)": [], "Campo (objetivo)": [], "Verdad de terreno (campo)": []}
    for lvl in range(5):
        s = make_leaf(rng, lvl, "source"); rows["Laboratorio (fuente)"].append((s.image, s.pct))
        t = make_leaf(rng, lvl, "target"); rows["Campo (objetivo)"].append((t.image, t.pct))
        m = np.full(t.image.shape, 245, np.uint8)
        m[t.labels == 1] = (70, 150, 80); m[t.labels == 2] = (235, 120, 35)
        rows["Verdad de terreno (campo)"].append((m, t.pct))
    fig, ax = plt.subplots(3, 5, figsize=(7.2, 4.6))
    for i, (name, items) in enumerate(rows.items()):
        for j, (im, pct) in enumerate(items):
            a = ax[i, j]; a.imshow(im, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(False)
            if i == 0:
                a.set_title(f"Nivel {j}", fontsize=9, color=INK)
            if i != 2:
                a.text(0.03, 0.04, f"{pct:.1f} %", transform=a.transAxes, fontsize=7.5, color="white",
                       bbox=dict(boxstyle="round,pad=0.2", fc="#00000088", ec="none"))
            if j == 0:
                a.set_ylabel(name, fontsize=8, color=INK)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(F, "fig2_banco_sintetico.png")); plt.close(fig)


def fig_curve():
    cs = pd.read_csv(os.path.join(R, "e3_curve_summary.csv"))
    cs["n"] = cs["n"].astype(str)
    xs = sorted([n for n in cs["n"].unique() if n != "ref"], key=int)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for f1, col, lab in (("QDA", BLUE, "F1 = QDA"), ("GBoost", ORANGE, "F1 = gradient boosting")):
        s = cs[cs.f1 == f1].set_index("n")
        m, sd = s.loc[xs, "kappa_mean"].values, s.loc[xs, "kappa_sd"].values
        x = np.arange(len(xs))
        ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.15, lw=0)
        ax.plot(x, m, color=col, lw=2, marker="o", ms=5, label=lab)
        ref = s.loc["ref", "kappa_mean"]
        ax.axhline(ref, color=col, lw=1.2, ls="--")
        ax.axhline(0.9 * ref, color=col, lw=0.8, ls=":")
        ax.text(len(xs) - 1 + 0.3, ref + 0.008, "referencia", color=col, fontsize=7.5, va="bottom")
        ax.text(len(xs) - 1 + 0.3, 0.9 * ref + 0.008, "90 % de la ref.", color=col, fontsize=7.5, va="bottom")
    ax.set_xticks(range(len(xs)), xs)
    ax.set_xlim(-0.2, len(xs) + 0.7)
    ax.set_xlabel("Imágenes del dominio objetivo añadidas al entrenamiento")
    ax.set_ylabel("κw cuadrático en el dominio objetivo")
    ax.set_ylim(min(0, ax.get_ylim()[0]), 1.02)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig3_adaptation_curve.png")); plt.close(fig)


def fig_decision():
    agg = pd.read_csv(os.path.join(R, "e2_configs_summary.csv"))
    s = json.load(open(os.path.join(R, "summary.json"), encoding="utf-8"))
    par = set(s["e4_pareto"])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for _, r in agg.iterrows():
        on = r.config in par
        ax.scatter(r.latency_ms_mean, r.kappa_tgt_mean, s=42 if on else 26, color=BLUE if on else GRAY,
                   edgecolor="white", linewidth=1.2, zorder=3 if on else 2)
    marks = [("S1 = S2" if s["S1"] == s["S2"] else "S1", s["S1"], ORANGE, (8, -14))]
    if s["S2"] != s["S1"]:
        marks.append(("S2", s["S2"], AQUA, (8, -14)))
    marks.append(("Máx. κw", s["single_metric"], AQUA, (-205, 8)))
    for tag, cfg, col, off in marks:
        r = agg[agg.config == cfg].iloc[0]
        ax.scatter(r.latency_ms_mean, r.kappa_tgt_mean, s=110, facecolor="none", edgecolor=col, linewidth=2, zorder=4)
        ax.annotate(f"{tag}: {r.config}", (r.latency_ms_mean, r.kappa_tgt_mean), xytext=off,
                    textcoords="offset points", fontsize=8, color=INK)
    b = agg[agg.config == "HSV+Regla"].iloc[0]
    ax.annotate("Línea base: HSV+Regla", (b.latency_ms_mean, b.kappa_tgt_mean), xytext=(8, 4), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30, 100]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.set_xlabel("Latencia F1–F2 por imagen (ms, escala logarítmica)")
    ax.set_ylabel("κw cuadrático en el dominio objetivo")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="No dominada (Pareto)"),
                       Line2D([], [], marker="o", ls="", color=GRAY, label="Dominada")], frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig4_decision_space.png")); plt.close(fig)


def fig_ranks():
    s = json.load(open(os.path.join(R, "summary.json"), encoding="utf-8"))
    scen = list(s["e4"])
    tabs = [pd.read_csv(os.path.join(R, f"e4_ranks_{x.split(' ')[0]}.csv"), index_col=0) for x in scen]
    n = len(tabs[0])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 0.42 * n + 1.6))
    for ax, t, title in zip(axes, tabs, scen):
        M = t.values
        ax.imshow(M, cmap="Blues_r", vmin=1, vmax=n + 2, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(M.shape[1]), [c.replace("Punto de referencia", "Punto ref.").replace("PROMETHEE II", "PROMETHEE") for c in t.columns],
                      rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(n), t.index, fontsize=7.5)
        for i in range(n):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:g}", ha="center", va="center", fontsize=7, color="white" if M[i, j] <= n / 2 else INK)
        ax.set_title(title, fontsize=9, color=INK)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig5_rankings.png")); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(F, exist_ok=True)
    fig_samples()
    if os.path.exists(os.path.join(R, "summary.json")):
        fig_curve(); fig_decision(); fig_ranks()
    print("figuras listas")
