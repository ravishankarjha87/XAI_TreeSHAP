"""Exact TreeSHAP explanations (XGBoost pred_contribs) of why zero-day flows are missed.

For each held-out family (seed-0 models from run_lofo.py):
  * mean |SHAP| of the binary detector on unseen-family flows (global attribution);
  * missed vs detected unseen flows (at the 1 %-FPR threshold): mean signed SHAP
    and cosine similarity of their mean attribution vector with benign traffic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from common import FAMILIES, PROC, RESULTS

CACHE = PROC / "lofo_cache"
N_MAX = 4000


def contribs(booster, X):
    return booster.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]  # drop bias column


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    rng = np.random.default_rng(0)
    glob_rows, sim_rows, signed_rows = [], [], []
    for fam in FAMILIES:
        f = CACHE / f"test_{fam}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        X, fams, feats = z["X"], z["fam"], list(z["feats"])
        p = z["score_Binary XGB p(attack)"]
        thr = float(z["thr_binary"])
        b = xgb.Booster(); b.load_model(CACHE / f"binary_{fam}.json")

        def pick(mask):
            idx = np.flatnonzero(mask)
            return idx if len(idx) <= N_MAX else rng.choice(idx, N_MAX, replace=False)

        unseen = fams == fam
        det, mis = unseen & (p > thr), unseen & (p <= thr)
        ben = fams == "Benign"
        S_u = contribs(b, X[pick(unseen)])
        S_b = contribs(b, X[pick(ben)])
        for j, c in enumerate(feats):
            glob_rows.append(dict(held_out=fam, feature=c, mean_abs_shap=np.abs(S_u[:, j]).mean()))
        r = dict(held_out=fam, n_unseen=int(unseen.sum()), n_detected=int(det.sum()), n_missed=int(mis.sum()))
        mb = S_b.mean(0)
        if det.sum() >= 10:
            S_d = contribs(b, X[pick(det)])
            r["cos_detected_vs_benign"] = cos(S_d.mean(0), mb)
        if mis.sum() >= 10:
            S_m = contribs(b, X[pick(mis)])
            r["cos_missed_vs_benign"] = cos(S_m.mean(0), mb)
            r["missed_margin_mean"] = float(S_m.sum(1).mean())
            for j, c in enumerate(feats):
                signed_rows.append(dict(held_out=fam, feature=c, group="missed", mean_shap=S_m[:, j].mean()))
        if det.sum() >= 10:
            for j, c in enumerate(feats):
                signed_rows.append(dict(held_out=fam, feature=c, group="detected", mean_shap=S_d[:, j].mean()))
        for j, c in enumerate(feats):
            signed_rows.append(dict(held_out=fam, feature=c, group="benign", mean_shap=S_b[:, j].mean()))
        sim_rows.append(r)
        print(r, flush=True)

    pd.DataFrame(glob_rows).to_csv(RESULTS / "shap_global_unseen.csv", index=False)
    pd.DataFrame(sim_rows).to_csv(RESULTS / "shap_missed_vs_detected.csv", index=False)
    pd.DataFrame(signed_rows).to_csv(RESULTS / "shap_signed_groups.csv", index=False)


if __name__ == "__main__":
    main()
