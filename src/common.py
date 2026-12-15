"""Shared paths, constants and helpers for the reproducible pipeline."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGS = ROOT / "paper" / "figures"
for _p in (PROC, RESULTS, FIGS):
    _p.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2]

# CICIDS2017 label -> attack family used for leave-one-family-out evaluation.
FAMILY_MAP = {
    "BENIGN": "Benign",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack Brute Force": "WebAttack",
    "Web Attack XSS": "WebAttack",
    "Web Attack Sql Injection": "WebAttack",
    "Bot": "Botnet",
    "Infiltration": "Infiltration",
    "Heartbleed": "Infiltration",  # 11 flows; grouped with Infiltration as a rare host-compromise family
}
FAMILIES = ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Botnet", "Infiltration"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def signed_log(x: np.ndarray) -> np.ndarray:
    """Variance-stabilising transform for heavy-tailed flow statistics."""
    return np.sign(x) * np.log1p(np.abs(x))


def save_json(obj, path: Path) -> None:
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=2, default=_default))
