"""Cross-tool case study: 'known' (Java CICFlowMeter) -> 'novel' (Python cicflowmeter).

1. Adversarial validation: can a classifier tell benign flows of the two tools apart?
2. Per-feature distribution shift between the two tools' benign traffic.
3. Cross-tool 'zero-day' evaluation as in the legacy notebook, but with thresholds
   calibrated on known validation data only.
4. Within-tool control: leave-one-attack-out inside the novel dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

import detectors as D
from common import PROC, RESULTS, SEEDS, save_json, set_seed, signed_log

FPR = 0.01


def adversarial_auc(A, B, seed=0, n=5000):
    rng = np.random.default_rng(seed)
    A = A[rng.choice(len(A), min(n, len(A)), replace=False)]
    B = B[rng.choice(len(B), min(n, len(B)), replace=False)]
    X = np.vstack([A, B]); y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    aucs, imps = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = xgb.XGBClassifier(n_estimators=200, max_depth=6, tree_method="hist", device=D.DEVICE, random_state=seed)
        m.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        imps.append(m.feature_importances_)
    return float(np.mean(aucs)), float(np.std(aucs)), np.mean(imps, 0)


def eval_detectors(Xtr, ytr, Xva, yva_benign, Xte, te_unseen, te_benign, seed):
    """Train on (Xtr, ytr) with 0 = benign; calibrate at 1 % benign-val FPR; score test."""
    sc = StandardScaler().fit(signed_log(Xtr))
    Z = lambda x: sc.transform(signed_log(x)).astype(np.float32)
    Ztr, Zva, Zte = Z(Xtr), Z(Xva), Z(Xte)
    multi = D.fit_multiclass(Xtr, ytr, seed)
    binary = D.fit_binary(Xtr, (ytr != 0).astype(int), seed)
    ae = D.AutoEncoder(Ztr.shape[1], seed=seed).fit(Ztr[ytr == 0])
    knn = D.KNN(seed=seed).fit(Ztr)
    ifo = D.IForest(seed).fit(Ztr[ytr == 0])
    fns = {
        "Binary XGB p(attack)": lambda X, Zx: binary.predict_proba(X)[:, 1],
        "MSP (1-max p)": lambda X, Zx: D.msp_score(multi, X),
        "Energy": lambda X, Zx: D.energy_score(multi, X),
        "kNN distance": lambda X, Zx: knn.score(Zx),
        "Isolation Forest": lambda X, Zx: ifo.score(Zx),
        "Autoencoder": lambda X, Zx: ae.score(Zx),
    }
    rows = []
    for k, f in fns.items():
        sv, st = f(Xva, Zva), f(Xte, Zte)
        thr = np.quantile(sv[yva_benign], 1 - FPR)
        rows.append(dict(detector=k,
                         auroc_vs_benign=roc_auc_score(np.r_[np.ones(te_unseen.sum()), np.zeros(te_benign.sum())],
                                                       np.r_[st[te_unseen], st[te_benign]]),
                         tpr_unseen=(st[te_unseen] > thr).mean(), fpr_benign=(st[te_benign] > thr).mean()))
    flag = (binary.predict(Xte) == 1) & (multi.predict_proba(Xte).max(1) < 0.7)
    rows.append(dict(detector="Legacy hybrid rule (tau=0.7)", auroc_vs_benign=np.nan,
                     tpr_unseen=flag[te_unseen].mean(), fpr_benign=flag[te_benign].mean()))
    return rows


def main():
    kn = pd.read_pickle(PROC / "custom_known.pkl")
    nv = pd.read_pickle(PROC / "custom_novel.pkl")
    feats = [c for c in kn.columns if c != "Label"]
    out = {}

    # 1. adversarial validation
    kb = kn.loc[kn.Label == "Normal", feats].to_numpy(np.float32)
    nb = nv.loc[nv.Label == "Normal", feats].to_numpy(np.float32)
    m, s, imp = adversarial_auc(kb, nb)
    out["adv_auc_benign_known_vs_novel"] = (m, s)
    m2, s2, _ = adversarial_auc(kn[feats].to_numpy(np.float32), nv[feats].to_numpy(np.float32))
    out["adv_auc_all_known_vs_novel"] = (m2, s2)
    # control: two random halves of the same tool's benign traffic
    rng = np.random.default_rng(0); p = rng.permutation(len(kb))
    m3, s3, _ = adversarial_auc(kb[p[: len(p) // 2]], kb[p[len(p) // 2:]])
    out["adv_auc_control_known_halves"] = (m3, s3)

    # 2. per-feature shift on benign traffic
    shift = []
    for j, c in enumerate(feats):
        ks = ks_2samp(kb[:, j], nb[:, j]).statistic
        mk, mn = np.median(kb[:, j]), np.median(nb[:, j])
        shift.append(dict(feature=c, ks=ks, median_known=mk, median_novel=mn, adv_importance=imp[j]))
    shift = pd.DataFrame(shift).sort_values("ks", ascending=False)
    shift.to_csv(RESULTS / "custom_feature_shift.csv", index=False)
    out["n_features_ks_gt_0.5"] = int((shift.ks > 0.5).sum())
    out["median_ks"] = float(shift.ks.median())

    # 3. cross-tool evaluation
    rows = []
    known_classes = ["Normal"] + sorted(set(kn.Label) - {"Normal"})
    enc = {c: i for i, c in enumerate(known_classes)}
    for seed in SEEDS:
        set_seed(seed)
        tr, va = train_test_split(kn, test_size=0.2, random_state=seed, stratify=kn.Label)
        Xte = nv[feats].to_numpy(np.float32)
        r = eval_detectors(tr[feats].to_numpy(np.float32), tr.Label.map(enc).to_numpy(),
                           va[feats].to_numpy(np.float32), (va.Label == "Normal").to_numpy(),
                           Xte, (nv.Label != "Normal").to_numpy(), (nv.Label == "Normal").to_numpy(), seed)
        for x in r:
            x.update(setting="cross-tool", held_out="all novel", seed=seed)
        rows += r

    # 4. within-tool control (novel dataset only)
    attacks = sorted(set(nv.Label) - {"Normal"})
    for held in attacks:
        for seed in SEEDS:
            set_seed(seed)
            rng = np.random.default_rng(seed)
            parts = {"tr": [], "va": [], "te": []}
            for c in ["Normal"] + attacks:
                idx = nv.index[nv.Label == c].to_numpy()
                if len(idx) > 30000:
                    idx = rng.choice(idx, 30000, replace=False)
                if c == held:
                    parts["te"].append(idx); continue
                a, b = train_test_split(idx, test_size=0.4, random_state=seed)
                v, t = train_test_split(b, test_size=0.5, random_state=seed)
                parts["tr"].append(a); parts["va"].append(v); parts["te"].append(t)
            tr, va, te = (nv.loc[np.concatenate(parts[k])] for k in ("tr", "va", "te"))
            cls = ["Normal"] + [a for a in attacks if a != held]
            e = {c: i for i, c in enumerate(cls)}
            r = eval_detectors(tr[feats].to_numpy(np.float32), tr.Label.map(e).to_numpy(),
                               va[feats].to_numpy(np.float32), (va.Label == "Normal").to_numpy(),
                               te[feats].to_numpy(np.float32), (te.Label == held).to_numpy(),
                               (te.Label == "Normal").to_numpy(), seed)
            for x in r:
                x.update(setting="within-tool", held_out=held, seed=seed)
            rows += r
        print("done", held, flush=True)

    pd.DataFrame(rows).to_csv(RESULTS / "custom_runs.csv", index=False)
    save_json(out, RESULTS / "custom_shift_summary.json")
    print(out)


if __name__ == "__main__":
    main()
