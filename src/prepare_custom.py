"""Build the cross-tool 'known' (Java CICFlowMeter) and 'novel' (Python cicflowmeter)
datasets on their shared features.

Unlike the legacy notebook, header rows that were concatenated into the novel
CSVs are removed explicitly instead of being coerced to zero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import PROC, RAW, RESULTS, save_json

# Python-cicflowmeter snake_case -> Java CICFlowMeter column names.
SPECIAL = {
    "flow_byts_s": "Flow Byts/s", "flow_pkts_s": "Flow Pkts/s",
    "fwd_pkts_s": "Fwd Pkts/s", "bwd_pkts_s": "Bwd Pkts/s",
    "fwd_byts_b_avg": "Fwd Byts/b Avg", "fwd_pkts_b_avg": "Fwd Pkts/b Avg",
    "bwd_byts_b_avg": "Bwd Byts/b Avg", "bwd_pkts_b_avg": "Bwd Pkts/b Avg",
    "down_up_ratio": "Down/Up Ratio", "cwr_flag_count": "CWE Flag Count",
    "totlen_fwd_pkts": "TotLen Fwd Pkts", "totlen_bwd_pkts": "TotLen Bwd Pkts",
}
UPPER = {"iat": "IAT", "fin": "FIN", "syn": "SYN", "rst": "RST", "psh": "PSH",
         "ack": "ACK", "urg": "URG", "ece": "ECE"}

NOVEL_LABELS = {"DDoS": "DDoS", "sql_injection": "SQLi", "Xss": "XSS",
                "csrf": "CSRF", "lfi_rfi": "LFI/RFI", "Normal": "Normal"}


def to_java(name: str) -> str:
    if name in SPECIAL:
        return SPECIAL[name]
    return " ".join(UPPER.get(w, w.capitalize()) for w in name.split("_"))


def main() -> None:
    known = pd.read_csv(RAW / "custom/known/combined_all_old.csv", low_memory=False)
    parts = []
    for f in sorted((RAW / "custom/novel").glob("*.csv")):
        d = pd.read_csv(f, dtype=str)
        d["source_file"] = f.name
        parts.append(d)
    novel = pd.concat(parts, ignore_index=True)
    n_novel_raw = len(novel)
    header_rows = novel["src_ip"].eq("src_ip") | novel["Label"].eq("Label")
    novel = novel.loc[~header_rows]
    novel = novel.rename(columns={c: to_java(c) for c in novel.columns if c not in ("Label", "source_file")})

    drop_ids = {"Src IP", "Dst IP", "Timestamp", "Src Port", "Dst Port", "Flow ID"}
    shared = sorted((set(known.columns) & set(novel.columns)) - drop_ids - {"Label"})

    kn = known[shared].apply(pd.to_numeric, errors="coerce")
    nv = novel[shared].apply(pd.to_numeric, errors="coerce")
    kn = kn.replace([np.inf, -np.inf], np.nan)
    nv = nv.replace([np.inf, -np.inf], np.nan)
    k_keep, n_keep = ~kn.isna().any(axis=1), ~nv.isna().any(axis=1)
    kn, nv = kn[k_keep].astype(np.float32), nv[n_keep].astype(np.float32)
    kn["Label"] = known.loc[k_keep, "Label"].astype(str).values
    nv["Label"] = novel.loc[n_keep, "Label"].map(NOVEL_LABELS).values
    assert nv["Label"].notna().all(), "unmapped novel label"

    kd, nd = len(kn), len(nv)
    kn = kn.drop_duplicates().reset_index(drop=True)
    nv = nv.drop_duplicates().reset_index(drop=True)

    kn.to_pickle(PROC / "custom_known.pkl")
    nv.to_pickle(PROC / "custom_novel.pkl")
    stats = {
        "known_rows": len(kn), "novel_rows": len(nv),
        "novel_raw_rows": n_novel_raw, "novel_header_rows_removed": int(header_rows.sum()),
        "known_dupes_dropped": kd - len(kn), "novel_dupes_dropped": nd - len(nv),
        "shared_features": shared, "n_shared_features": len(shared),
        "known_only_features": sorted(set(known.columns) - set(shared) - {"Label"}),
        "novel_only_features": sorted(set(novel.columns) - set(shared) - {"Label", "source_file"}),
        "known_label_counts": kn["Label"].value_counts().to_dict(),
        "novel_label_counts": nv["Label"].value_counts().to_dict(),
    }
    save_json(stats, RESULTS / "custom_dataset_stats.json")
    print({k: v for k, v in stats.items() if not isinstance(v, list)})


if __name__ == "__main__":
    main()
