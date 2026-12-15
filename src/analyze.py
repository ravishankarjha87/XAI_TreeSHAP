"""Aggregate results, run statistical tests on REAL per-fold values, draw paper figures."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import friedmanchisquare, wilcoxon

from common import FAMILIES, FIGS, RESULTS, save_json

# Categorical/sequential palette (colour-vision-deficiency checked), light mode, fixed slot order.
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300,
})

SCORE_DETECTORS = ["Binary XGB p(attack)", "MSP (1-max p)", "Energy", "Mahalanobis",
                   "kNN distance", "Isolation Forest", "Autoencoder"]
SHORT = {"Binary XGB p(attack)": "Binary XGB", "MSP (1-max p)": "MSP", "Energy": "Energy",
         "Mahalanobis": "Mahalanobis", "kNN distance": "kNN", "Isolation Forest": "iForest",
         "Autoencoder": "Autoencoder", "Binary XGB OR Autoencoder": "XGB ∨ AE",
         "Binary XGB OR kNN distance": "XGB ∨ kNN", "Legacy hybrid rule (tau=0.7)": "Legacy rule"}
FAM_LABEL = {"BruteForce": "Brute force", "WebAttack": "Web attack", "PortScan": "Port scan"}


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)


def heat(ax, M, rows, cols, fmt="{:.2f}", vmin=0, vmax=1):
    ax.imshow(M, cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5,
                    color="white" if (v - vmin) / (vmax - vmin) > 0.55 else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def lofo():
    df = pd.read_csv(RESULTS / "lofo_runs.csv")
    out = {}
    agg = df.groupby(["held_out", "detector"]).agg(
        auroc_vs_benign=("auroc_vs_benign", "mean"), auroc_vs_benign_sd=("auroc_vs_benign", "std"),
        auroc_vs_known=("auroc_vs_known", "mean"), auroc_vs_known_sd=("auroc_vs_known", "std"),
        tpr_unseen=("tpr_unseen", "mean"), tpr_unseen_sd=("tpr_unseen", "std"),
        fpr_benign=("fpr_benign", "mean"), tpr_known_attacks=("tpr_known_attacks", "mean"),
        n_unseen=("n_unseen", "mean")).reset_index()
    agg.to_csv(RESULTS / "lofo_summary_by_family.csv", index=False)

    overall = df.groupby(["detector", "seed"])[["auroc_vs_benign", "auroc_vs_known", "tpr_unseen", "fpr_benign",
                                                 "tpr_known_attacks"]].mean().groupby("detector").agg(["mean", "std"])
    overall.columns = ["_".join(c) for c in overall.columns]
    overall = overall.sort_values("tpr_unseen_mean", ascending=False)
    overall.to_csv(RESULTS / "lofo_overall.csv")
    closed = df.groupby("held_out")[["known_macro_f1", "known_binary_f1"]].agg(["mean", "std"])
    closed.columns = ["_".join(c) for c in closed.columns]
    closed.to_csv(RESULTS / "lofo_closed_set.csv")

    fams = [f for f in FAMILIES if f in set(df.held_out)]
    flab = [FAM_LABEL.get(f, f) for f in fams]
    dets_all = SCORE_DETECTORS + ["Binary XGB OR Autoencoder", "Binary XGB OR kNN distance", "Legacy hybrid rule (tau=0.7)"]
    piv = lambda col, dets: agg.pivot(index="detector", columns="held_out", values=col).loc[dets, fams].to_numpy()

    # Figure: AUROC (vs benign) and TPR@1%FPR heatmaps
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1, 1.0]))
    heat(axs[0], piv("auroc_vs_benign", SCORE_DETECTORS), [SHORT[d] for d in SCORE_DETECTORS], flab, vmin=0.5)
    axs[0].set_title("(a) AUROC, unseen family vs benign", fontsize=8, color=INK, loc="left")
    heat(axs[1], piv("tpr_unseen", dets_all), [SHORT[d] for d in dets_all], flab)
    axs[1].set_title("(b) Detection rate at 1% benign FPR", fontsize=8, color=INK, loc="left")
    fig.tight_layout()
    save(fig, "fig_lofo_heatmaps")

    # Statistical tests: Friedman + Nemenyi over families (blocks), seed-averaged AUROC
    for metric in ("auroc_vs_benign", "auroc_vs_known", "tpr_unseen"):
        dets = SCORE_DETECTORS
        M = df[df.detector.isin(dets)].groupby(["held_out", "detector"])[metric].mean().unstack()[dets]
        stat, p = friedmanchisquare(*[M[d] for d in dets])
        nem = sp.posthoc_nemenyi_friedman(M.to_numpy())
        nem.index = nem.columns = [SHORT[d] for d in dets]
        nem.to_csv(RESULTS / f"nemenyi_{metric}.csv")
        ranks = M.rank(axis=1, ascending=False).mean().rename(index=SHORT).sort_values()
        out[f"friedman_{metric}"] = dict(chi2=stat, p=p, k=len(dets), N=len(M), avg_ranks=ranks.to_dict())
        if metric == "tpr_unseen":
            cd_plot(ranks, len(M), nem, "fig_cd_tpr")
    # paired Wilcoxon: best union vs binary alone, MSP vs energy (per family x seed)
    def paired(a, b, metric):
        A = df[df.detector == a].set_index(["held_out", "seed"])[metric]
        B = df[df.detector == b].set_index(["held_out", "seed"])[metric]
        A, B = A.align(B, join="inner")
        s, p = wilcoxon(A, B)
        return dict(a=a, b=b, metric=metric, n=len(A), median_diff=float(np.median(A - B)), W=s, p=p)
    out["wilcoxon"] = [paired("Binary XGB OR Autoencoder", "Binary XGB p(attack)", "tpr_unseen"),
                       paired("Binary XGB OR Autoencoder", "Binary XGB p(attack)", "fpr_benign"),
                       paired("Energy", "MSP (1-max p)", "auroc_vs_known"),
                       paired("Binary XGB p(attack)", "Legacy hybrid rule (tau=0.7)", "tpr_unseen")]
    return out


def cd_plot(ranks, N, nem, name, alpha=0.05):
    k = len(ranks)
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}[k]
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    fig, ax = plt.subplots(figsize=(3.5, 1.7))
    lo, hi = 1, k
    ax.set_xlim(lo - 2.2, hi + 2.2); ax.set_ylim(-1.6, 1.2)
    ax.hlines(0, lo, hi, color=INK2, lw=0.8)
    for t in range(lo, hi + 1):
        ax.vlines(t, 0, 0.08, color=INK2, lw=0.8); ax.text(t, 0.18, str(t), ha="center", fontsize=7, color=INK2)
    names, vals = list(ranks.index), list(ranks.values)
    for i, (n, v) in enumerate(zip(names, vals)):
        left = i < (k + 1) // 2
        y = -0.35 - 0.28 * (i if left else k - 1 - i)
        xe = lo - 0.25 if left else hi + 0.25
        ax.plot([v, v, xe], [0, y, y], color=INK, lw=0.7)
        ax.text(xe + (-0.03 if left else 0.03), y, f"{n} ({v:.2f})", ha="right" if left else "left",
                va="center", fontsize=7, color=INK)
    ax.hlines(0.75, lo, lo + cd, color=INK, lw=1.5)
    ax.text(lo + cd / 2, 0.88, f"CD = {cd:.2f}", ha="center", fontsize=7, color=INK)
    # cliques of non-significantly different methods
    order = list(ranks.index); yb = -0.12
    for i in range(k):
        j = max([j for j in range(i, k) if all(nem.loc[order[a], order[b]] > alpha
                                                 for a in range(i, j + 1) for b in range(i, j + 1))])
        if j > i and not any(i2 <= i and j2 >= j for i2, j2 in getattr(cd_plot, "_seen", [])):
            ax.hlines(yb, vals[i] - 0.05, vals[j] + 0.05, color=CAT[0], lw=2.2); yb -= 0.1
            cd_plot._seen = getattr(cd_plot, "_seen", []) + [(i, j)]
    cd_plot._seen = []
    ax.axis("off")
    save(fig, name)


def custom():
    out = json.loads((RESULTS / "custom_shift_summary.json").read_text())
    df = pd.read_csv(RESULTS / "custom_runs.csv")
    summ = df.groupby(["setting", "detector"])[["auroc_vs_benign", "tpr_unseen", "fpr_benign"]].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.to_csv(RESULTS / "custom_summary.csv")
    within = df[df.setting == "within-tool"].groupby(["held_out", "detector"])[["auroc_vs_benign", "tpr_unseen", "fpr_benign"]].mean()
    within.to_csv(RESULTS / "custom_within_by_attack.csv")

    dets = ["Binary XGB p(attack)", "MSP (1-max p)", "Energy", "kNN distance", "Isolation Forest", "Autoencoder",
            "Legacy hybrid rule (tau=0.7)"]
    s = summ.reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    y = np.arange(len(dets))
    for ax, col, title in ((axs[0], "tpr_unseen", "(a) Detection rate of held-out attacks"),
                           (axs[1], "fpr_benign", "(b) False-positive rate on benign flows")):
        for k, (setting, c) in enumerate((("within-tool", CAT[0]), ("cross-tool", CAT[1]))):
            v = s[s.setting == setting].set_index("detector").loc[dets, f"{col}_mean"].to_numpy()
            ax.barh(y + (k - 0.5) * 0.38, v, height=0.34, color=c, label=setting, edgecolor="white", linewidth=0.6)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.set_xlim(0, 1); ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.axvline(0.01, color=INK2, lw=0.6, ls=":") if col == "fpr_benign" else None
    axs[0].set_yticks(y, [SHORT[d] for d in dets]); axs[0].invert_yaxis()
    axs[0].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_cross_tool")

    sh = pd.read_csv(RESULTS / "custom_feature_shift.csv").head(15)
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.barh(range(len(sh)), sh.ks, color=CAT[1], height=0.6)
    ax.set_yticks(range(len(sh)), sh.feature); ax.invert_yaxis()
    ax.set_xlabel("KS statistic (benign flows, Java vs Python)")
    ax.set_xlim(0, 1); ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_feature_shift")
    return out


def balancing():
    f = RESULTS / "balancing_runs.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f, keep_default_na=False, na_values=[""])
    if df.held_out.nunique() < len(FAMILIES):
        return {}
    strat = ["None", "Class weights", "Downsample + SMOTE", "Downsample + CTGAN"]
    summ = df.groupby("strategy")[["known_macro_f1", "minority_f1", "msp_auroc_vs_known", "msp_tpr_unseen",
                                   "energy_auroc_vs_known", "energy_tpr_unseen"]].agg(["mean", "std"]).loc[strat]
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.to_csv(RESULTS / "balancing_summary.csv")
    out = {}
    M = df.pivot(index="held_out", columns="strategy", values="msp_auroc_vs_known")[strat]
    s, p = friedmanchisquare(*[M[c] for c in strat]); out["friedman_msp_auroc"] = dict(chi2=s, p=p, N=len(M))
    M2 = df.pivot(index="held_out", columns="strategy", values="known_macro_f1")[strat]
    s, p = friedmanchisquare(*[M2[c] for c in strat]); out["friedman_macro_f1"] = dict(chi2=s, p=p, N=len(M2))

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True)
    for ax, col, title in ((axs[0], "known_macro_f1", "(a) Macro-F1 on known classes"),
                           (axs[1], "msp_auroc_vs_known", "(b) MSP AUROC, unseen vs known")):
        for i, st in enumerate(strat):
            v = df[df.strategy == st][col].to_numpy()
            ax.scatter(v, np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), s=14, color=CAT[0],
                       edgecolor="white", linewidth=0.5, zorder=3)
            ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.4, zorder=4)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    axs[0].set_yticks(range(len(strat)), strat); axs[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "fig_balancing")
    return out


def shap_figs():
    g = RESULTS / "shap_global_unseen.csv"
    if not g.exists():
        return {}
    df = pd.read_csv(g)
    piv = df.pivot(index="feature", columns="held_out", values="mean_abs_shap")
    fams = [f for f in FAMILIES if f in piv.columns]
    piv = piv[fams]
    norm = piv / piv.sum(0)
    top = norm.max(1).sort_values(ascending=False).head(12).index
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    M = norm.loc[top].to_numpy()
    heat(ax, M, list(top), [FAM_LABEL.get(f, f) for f in fams], fmt="{:.2f}", vmin=0, vmax=float(M.max()))
    ax.set_title("Share of mean |SHAP| on unseen-family flows", fontsize=8, loc="left", color=INK)
    fig.tight_layout()
    save(fig, "fig_shap_heatmap")
    sim = pd.read_csv(RESULTS / "shap_missed_vs_detected.csv")
    return {"shap_similarity": sim.to_dict(orient="records")}


def main():
    stats = {}
    stats["lofo"] = lofo()
    if (RESULTS / "custom_runs.csv").exists():
        stats["custom"] = custom()
    stats["balancing"] = balancing()
    stats["shap"] = shap_figs()
    save_json(stats, RESULTS / "statistics.json")
    print(json.dumps(stats, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
