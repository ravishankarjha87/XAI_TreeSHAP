"""Clean CICIDS2017 MachineLearningCVE CSVs into a single feature matrix.

Fixes the legacy bug where 'Web Attack \x96 ...' labels were silently dropped
because of a Windows-1252 en-dash in the raw files.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from common import FAMILY_MAP, PROC, RAW, RESULTS, save_json


def normalise_label(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^Web Attack\s*\S*\s+", "Web Attack ", s)  # strip the mangled dash
    return s


def main() -> None:
    frames = []
    for f in sorted((RAW / "cicids2017").glob("*.csv")):
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        df["Label"] = df["Label"].astype(str).map(normalise_label)
        df["source_file"] = f.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    n_raw = len(df)

    unknown = set(df["Label"].unique()) - set(FAMILY_MAP)
    assert not unknown, f"Unmapped labels: {unknown}"

    # 'Fwd Header Length.1' is an exact duplicate column in the public release.
    df = df.drop(columns=[c for c in ["Fwd Header Length.1"] if c in df.columns])
    # Destination port is dropped to prevent port-based shortcuts that would not
    # transfer to a genuinely new attack.
    df = df.drop(columns=["Destination Port"])

    feat_cols = [c for c in df.columns if c not in ("Label", "source_file")]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    X = X.replace([np.inf, -np.inf], np.nan)
    n_nan_rows = int(X.isna().any(axis=1).sum())
    keep = ~X.isna().any(axis=1)
    df, X = df.loc[keep], X.loc[keep]

    const = [c for c in feat_cols if X[c].nunique() <= 1]
    X = X.drop(columns=const)
    feat_cols = list(X.columns)

    out = X.astype(np.float32)
    out["Label"] = df["Label"].values
    n_before_dedup = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    out["Family"] = out["Label"].map(FAMILY_MAP)

    out.to_pickle(PROC / "cicids2017_clean.pkl")
    stats = {
        "raw_rows": n_raw,
        "rows_with_nan_or_inf_dropped": n_nan_rows,
        "duplicates_dropped": n_before_dedup - len(out),
        "final_rows": len(out),
        "n_features": len(feat_cols),
        "constant_features_dropped": const,
        "features": feat_cols,
        "label_counts": out["Label"].value_counts().to_dict(),
        "family_counts": out["Family"].value_counts().to_dict(),
    }
    save_json(stats, RESULTS / "cicids2017_dataset_stats.json")
    print({k: v for k, v in stats.items() if k != "features"})


if __name__ == "__main__":
    main()
