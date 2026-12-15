"""Does class rebalancing (SMOTE / CTGAN) help zero-day detection?

Uses the same LOFO splits as run_lofo.py (seed 0). Only the multi-class model's
training data changes; validation/test are identical across strategies.
CTGAN uses conditional sampling with *rejection*: a generated row is kept only if
its decoded label equals the requested class (the legacy notebook overwrote labels).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score, roc_auc_score

import detectors as D
from common import FAMILIES, PROC, RESULTS, set_seed
from run_lofo import make_split

TARGET = 10_000
SEED = 0


def downsample(X, y, rng):
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        keep.append(rng.choice(idx, TARGET, replace=False) if len(idx) > TARGET else idx)
    keep = np.concatenate(keep)
    return X[keep], y[keep]


def ctgan_augment(X, y, feats, rng, log):
    from ctgan import CTGAN

    counts = pd.Series(y).value_counts()
    minority = counts[counts < TARGET].index.tolist()
    if not minority:
        return X, y
    mask = np.isin(y, minority)
    df = pd.DataFrame(X[mask], columns=feats)
    df["cls"] = y[mask].astype(str)
    model = CTGAN(epochs=100, batch_size=500, verbose=False, cuda=True)
    t = time.time()
    model.fit(df, discrete_columns=["cls"])
    Xs, ys = [X], [y]
    for c in minority:
        need = TARGET - counts[c]
        got, tried = [], 0
        while sum(len(g) for g in got) < need and tried < 20 * need:
            s = model.sample(n=max(need, 1000), condition_column="cls", condition_value=str(c))
            tried += len(s)
            got.append(s[s.cls == str(c)])
        g = pd.concat(got).head(need)
        acc = sum(len(x) for x in got) / max(tried, 1)
        real = X[y == c]
        ks_ok = np.mean([ks_2samp(real[:, j], g[feats[j]].to_numpy()).pvalue > 0.05 for j in range(len(feats))])
        log.append(dict(cls=int(c), n_real=int(counts[c]), n_synth=len(g), label_acceptance=acc,
                        frac_features_ks_pass=ks_ok))
        Xs.append(g[feats].to_numpy(np.float32)); ys.append(np.full(len(g), c))
    log.append(dict(fit_seconds=time.time() - t))
    return np.vstack(Xs), np.concatenate(ys)


def main():
    df = pd.read_pickle(PROC / "cicids2017_clean.pkl")
    rows, ctgan_log = [], []
    for held in FAMILIES:
        set_seed(SEED)
        rng = np.random.default_rng(SEED)
        tr, va, te, feats = make_split(df, held, SEED)
        known = ["Benign"] + [f for f in FAMILIES if f != held]
        enc = {f: i for i, f in enumerate(known)}
        Xtr, Xva, Xte = (d[feats].to_numpy(np.float32) for d in (tr, va, te))
        ytr = tr.Family.map(enc).to_numpy()
        fam_va, fam_te = va.Family.to_numpy(), te.Family.to_numpy()
        unseen, benign_va = fam_te == held, fam_va == "Benign"
        yk = pd.Series(fam_te[~unseen]).map(enc).to_numpy()

        variants = {}
        variants["None"] = (Xtr, ytr, None)
        variants["Class weights"] = (Xtr, ytr, "balanced")
        Xd, yd = downsample(Xtr, ytr, rng)
        k = max(1, min(5, pd.Series(yd).value_counts().min() - 1))
        Xs, ys = SMOTE(sampling_strategy={c: TARGET for c in np.unique(yd) if (yd == c).sum() < TARGET},
                       k_neighbors=k, random_state=SEED).fit_resample(Xd, yd)
        variants["Downsample + SMOTE"] = (Xs.astype(np.float32), ys, None)
        log = []
        Xc, yc = ctgan_augment(Xd, yd, feats, rng, log)
        for l in log:
            l["held_out"] = held
        ctgan_log += log
        variants["Downsample + CTGAN"] = (Xc, yc, None)

        for name, (X, y, w) in variants.items():
            m = D.fit_multiclass(X, y, SEED, sample_weight=w)
            pred = m.predict(Xte[~unseen])
            per_class = f1_score(yk, pred, average=None, labels=list(range(len(known))))
            sv_msp, st_msp = D.msp_score(m, Xva), D.msp_score(m, Xte)
            sv_e, st_e = D.energy_score(m, Xva), D.energy_score(m, Xte)
            r = dict(held_out=held, strategy=name, n_train=len(y),
                     known_macro_f1=per_class.mean(),
                     minority_f1=np.mean([per_class[c] for c in range(1, len(known))
                                          if (ytr == c).sum() < TARGET] or [np.nan]))
            for tag, sv, st in (("msp", sv_msp, st_msp), ("energy", sv_e, st_e)):
                thr = np.quantile(sv[benign_va], 0.99)
                r[f"{tag}_auroc_vs_known"] = roc_auc_score(unseen, st)
                r[f"{tag}_tpr_unseen"] = (st[unseen] > thr).mean()
            rows.append(r)
            print(held, name, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "balancing_runs.csv", index=False)
        pd.DataFrame(ctgan_log).to_csv(RESULTS / "ctgan_fidelity.csv", index=False)


if __name__ == "__main__":
    main()
