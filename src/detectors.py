"""Novelty / anomaly scorers. Every score is oriented so that HIGHER = more novel."""
from __future__ import annotations

import numpy as np
import torch
import xgboost as xgb
from scipy.special import logsumexp
from sklearn.ensemble import IsolationForest
from sklearn.utils.class_weight import compute_sample_weight

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

XGB_PARAMS = dict(
    n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.8,
    colsample_bytree=0.8, tree_method="hist", device=DEVICE, n_jobs=8,
)


# ---------------------------------------------------------------- classifiers
def fit_multiclass(X, y, seed, sample_weight="balanced"):
    w = compute_sample_weight("balanced", y) if sample_weight == "balanced" else None
    m = xgb.XGBClassifier(objective="multi:softprob", num_class=int(y.max()) + 1,
                          random_state=seed, **XGB_PARAMS)
    m.fit(X, y, sample_weight=w)
    return m


def fit_binary(X, y, seed):
    w = compute_sample_weight("balanced", y)
    m = xgb.XGBClassifier(objective="binary:logistic", random_state=seed, **XGB_PARAMS)
    m.fit(X, y, sample_weight=w)
    return m


def margins(model, X):
    return model.get_booster().inplace_predict(X, predict_type="margin")


def msp_score(model, X):
    """1 - maximum softmax probability (Hendrycks & Gimpel baseline)."""
    return 1.0 - model.predict_proba(X).max(axis=1)


def energy_score(model, X):
    """Negative free energy of the logits (Liu et al., 2020): higher = more novel."""
    return -logsumexp(margins(model, X), axis=1)


# ---------------------------------------------------------- distance-based
class Mahalanobis:
    """Class-conditional Gaussian with tied covariance (Lee et al., 2018)."""

    def fit(self, Z, y):
        self.classes = np.unique(y)
        self.mu = np.stack([Z[y == c].mean(0) for c in self.classes])
        Zc = Z - self.mu[np.searchsorted(self.classes, y)]
        cov = np.cov(Zc, rowvar=False) + 1e-3 * np.eye(Z.shape[1])
        self.P = torch.tensor(np.linalg.pinv(cov), device=DEVICE, dtype=torch.float32)
        self.mu_t = torch.tensor(self.mu, device=DEVICE, dtype=torch.float32)
        return self

    @torch.no_grad()
    def score(self, Z, bs=65536):
        out = []
        for i in range(0, len(Z), bs):
            z = torch.tensor(Z[i:i + bs], device=DEVICE, dtype=torch.float32)
            d = z[:, None, :] - self.mu_t[None]
            m = torch.einsum("nkd,de,nke->nk", d, self.P, d)
            out.append(m.min(1).values.cpu().numpy())
        return np.concatenate(out)


class KNN:
    """Distance to the k-th nearest training sample (Sun et al., 2022), GPU brute force."""

    def __init__(self, k=5, max_ref=40000, seed=0):
        self.k, self.max_ref, self.seed = k, max_ref, seed

    def fit(self, Z):
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(Z), min(self.max_ref, len(Z)), replace=False)
        self.ref = torch.tensor(Z[idx], device=DEVICE, dtype=torch.float32)
        return self

    @torch.no_grad()
    def score(self, Z, bs=4096):
        out = []
        for i in range(0, len(Z), bs):
            z = torch.tensor(Z[i:i + bs], device=DEVICE, dtype=torch.float32)
            d = torch.cdist(z, self.ref)
            out.append(d.topk(self.k, largest=False).values[:, -1].cpu().numpy())
        return np.concatenate(out)


# ------------------------------------------------------- benign-only models
class IForest:
    def __init__(self, seed=0):
        self.m = IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=8)

    def fit(self, Z):
        self.m.fit(Z)
        return self

    def score(self, Z):
        return -self.m.score_samples(Z)


class AutoEncoder:
    """Under-complete MLP autoencoder trained on benign traffic only."""

    def __init__(self, d_in, seed=0, epochs=30, bs=1024):
        torch.manual_seed(seed)
        h = max(8, d_in // 4)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, h), torch.nn.ReLU(),
            torch.nn.Linear(h, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, d_in)).to(DEVICE)
        self.epochs, self.bs = epochs, bs

    def fit(self, Z):
        Zt = torch.tensor(Z, dtype=torch.float32, device=DEVICE)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(Zt), device=DEVICE)
            for i in range(0, len(Zt), self.bs):
                b = Zt[perm[i:i + self.bs]]
                loss = torch.mean((self.net(b) - b) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def score(self, Z, bs=65536):
        self.net.eval()
        out = []
        for i in range(0, len(Z), bs):
            z = torch.tensor(Z[i:i + bs], dtype=torch.float32, device=DEVICE)
            out.append(torch.mean((self.net(z) - z) ** 2, dim=1).cpu().numpy())
        return np.concatenate(out)
