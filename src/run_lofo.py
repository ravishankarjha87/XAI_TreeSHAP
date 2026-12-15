"""Leave-one-attack-family-out (LOFO) zero-day evaluation on CICIDS2017.

For every held-out family F and seed s:
  * train: benign + all families except F (60 % of each known family)
  * val:   benign + known families (20 %) -> used ONLY for threshold calibration
  * test:  disjoint benign + known families (20 %) + all flows of F
Thresholds are set at the 99th percentile of benign validation scores (1 % FPR
budget) and never tuned on test data.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import detectors as D
from common import FAMILIES, PROC, RESULTS, SEEDS, set_seed, signed_log

N_BENIGN = dict(train=150_000, val=50_000, test=100_000)
CAP_PER_FAMILY = 30_000
FPR_BUDGET = 0.01
CACHE = PROC / "lofo_cache"
CACHE.mkdir(exist_ok=True)


def make_split(df, held_out, seed):
    rng = np.random.default_rng(seed)
    feats = [c for c in df.columns if c not in ("Label", "Family")]
    ben = df.index[df.Family == "Benign"].to_numpy()
    ben = rng.permutation(ben)[: sum(N_BENIGN.values())]
    b_tr = ben[: N_BENIGN["train"]]
    b_va = ben[N_BENIGN["train"]: N_BENIGN["train"] + N_BENIGN["val"]]
    b_te = ben[N_BENIGN["train"] + N_BENIGN["val"]:]

    tr, va, te = [b_tr], [b_va], [b_te]
    for fam in FAMILIES:
        idx = df.index[df.Family == fam].to_numpy()
        if len(idx) > CAP_PER_FAMILY:
            idx = rng.choice(idx, CAP_PER_FAMILY, replace=False)
        if fam == held_out:
            te.append(idx)
            continue
        strat = df.loc[idx, "Label"].to_numpy()
        strat = strat if pd.Series(strat).value_counts().min() >= 5 else None
        i_tr, i_tmp = train_test_split(idx, test_size=0.4, random_state=seed, stratify=strat)
        s2 = df.loc[i_tmp, "Label"].to_numpy()
        s2 = s2 if pd.Series(s2).value_counts().min() >= 2 else None
        i_va, i_te = train_test_split(i_tmp, test_size=0.5, random_state=seed, stratify=s2)
        tr.append(i_tr), va.append(i_va), te.append(i_te)
    get = lambda parts: df.loc[np.concatenate(parts)]
    return get(tr), get(va), get(te), feats


def tpr_at(score_val_benign, score_test, mask_pos, mask_neg):
    thr = np.quantile(score_val_benign, 1 - FPR_BUDGET)
    flag = score_test > thr
    return flag[mask_pos].mean(), flag[mask_neg].mean(), flag


def run_one(df, held_out, seed):
    set_seed(seed)
    tr, va, te, feats = make_split(df, held_out, seed)
    known = ["Benign"] + [f for f in FAMILIES if f != held_out]
    enc = {f: i for i, f in enumerate(known)}

    Xtr, Xva, Xte = (d[feats].to_numpy(np.float32) for d in (tr, va, te))
    ytr = tr.Family.map(enc).to_numpy()
    yva_fam, yte_fam = va.Family.to_numpy(), te.Family.to_numpy()

    scaler = StandardScaler().fit(signed_log(Xtr))
    Ztr, Zva, Zte = (scaler.transform(signed_log(x)).astype(np.float32) for x in (Xtr, Xva, Xte))

    unseen = yte_fam == held_out
    benign_te = yte_fam == "Benign"
    known_att_te = ~unseen & ~benign_te
    benign_va = yva_fam == "Benign"

    t0 = time.time()
    multi = D.fit_multiclass(Xtr, ytr, seed)
    binary = D.fit_binary(Xtr, (ytr != 0).astype(int), seed)
    maha = D.Mahalanobis().fit(Ztr, ytr)
    knn = D.KNN(k=5, seed=seed).fit(Ztr)
    ztr_ben = Ztr[ytr == 0]
    iforest = D.IForest(seed).fit(ztr_ben)
    ae = D.AutoEncoder(Ztr.shape[1], seed=seed).fit(ztr_ben)
    fit_s = time.time() - t0

    scores = {
        "Binary XGB p(attack)": lambda X, Z: binary.predict_proba(X)[:, 1],
        "MSP (1-max p)": lambda X, Z: D.msp_score(multi, X),
        "Energy": lambda X, Z: D.energy_score(multi, X),
        "Mahalanobis": lambda X, Z: maha.score(Z),
        "kNN distance": lambda X, Z: knn.score(Z),
        "Isolation Forest": lambda X, Z: iforest.score(Z),
        "Autoencoder": lambda X, Z: ae.score(Z),
    }
    S_va = {k: f(Xva, Zva) for k, f in scores.items()}
    S_te = {k: f(Xte, Zte) for k, f in scores.items()}

    rows = []
    for name in scores:
        sv, st = S_va[name], S_te[name]
        tpr, fpr, _ = tpr_at(sv[benign_va], st, unseen, benign_te)
        rows.append(dict(
            detector=name,
            auroc_vs_benign=roc_auc_score(np.r_[np.ones(unseen.sum()), np.zeros(benign_te.sum())],
                                          np.r_[st[unseen], st[benign_te]]),
            auroc_vs_known=roc_auc_score(unseen, st),
            tpr_unseen=tpr, fpr_benign=fpr,
            tpr_known_attacks=(st[known_att_te] > np.quantile(sv[benign_va], 1 - FPR_BUDGET)).mean(),
        ))

    # Union detectors: supervised binary OR benign-only anomaly model, each at half the budget.
    def half_flag(name):
        thr = np.quantile(S_va[name][benign_va], 1 - FPR_BUDGET / 2)
        return S_te[name] > thr

    for other in ("Autoencoder", "kNN distance"):
        flag = half_flag("Binary XGB p(attack)") | half_flag(other)
        rows.append(dict(detector=f"Binary XGB OR {other}", auroc_vs_benign=np.nan, auroc_vs_known=np.nan,
                         tpr_unseen=flag[unseen].mean(), fpr_benign=flag[benign_te].mean(),
                         tpr_known_attacks=flag[known_att_te].mean()))

    # The legacy hybrid rule: binary says attack AND max multi-class probability < 0.7.
    bpred = binary.predict(Xte) == 1
    maxp = 1 - S_te["MSP (1-max p)"]
    flag = bpred & (maxp < 0.7)
    rows.append(dict(detector="Legacy hybrid rule (tau=0.7)", auroc_vs_benign=np.nan, auroc_vs_known=np.nan,
                     tpr_unseen=flag[unseen].mean(), fpr_benign=flag[benign_te].mean(),
                     tpr_known_attacks=flag[known_att_te].mean()))

    # Closed-set quality on known classes.
    known_mask = ~unseen
    yte_known = pd.Series(yte_fam[known_mask]).map(enc).to_numpy()
    macro_f1 = f1_score(yte_known, multi.predict(Xte[known_mask]), average="macro")
    bin_f1 = f1_score(yte_known != 0, bpred[known_mask])

    for r in rows:
        r.update(held_out=held_out, seed=seed, n_unseen=int(unseen.sum()),
                 known_macro_f1=macro_f1, known_binary_f1=bin_f1, fit_seconds=fit_s)

    if seed == SEEDS[0]:
        multi.get_booster().save_model(CACHE / f"multi_{held_out}.json")
        binary.get_booster().save_model(CACHE / f"binary_{held_out}.json")
        np.savez_compressed(
            CACHE / f"test_{held_out}.npz", X=Xte, fam=yte_fam.astype(str), feats=np.array(feats),
            thr_binary=np.quantile(S_va["Binary XGB p(attack)"][benign_va], 1 - FPR_BUDGET),
            **{f"score_{k}": v for k, v in S_te.items()},
            **{f"val_benign_{k}": v[benign_va] for k, v in S_va.items()},
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=FAMILIES)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    a = ap.parse_args()
    df = pd.read_pickle(PROC / "cicids2017_clean.pkl")
    out = RESULTS / "lofo_runs.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    for fam in a.families:
        for s in a.seeds:
            if len(done) and ((done.held_out == fam) & (done.seed == s)).any():
                continue
            t = time.time()
            rows = pd.DataFrame(run_one(df, fam, s))
            done = pd.concat([done, rows], ignore_index=True)
            done.to_csv(out, index=False)
            best = rows.loc[rows.tpr_unseen.idxmax()]
            print(f"[{fam} s{s}] {time.time()-t:.0f}s  macroF1={rows.known_macro_f1[0]:.3f} "
                  f"best={best.detector} TPR={best.tpr_unseen:.3f}", flush=True)


if __name__ == "__main__":
    main()
