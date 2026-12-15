# Do Supervised Intrusion Detectors Recognise Zero-Day Attacks?

Code, results and manuscript for the paper

> **Do Supervised Intrusion Detectors Recognise Zero-Day Attacks? A Leave-One-Family-Out and Cross-Tool Evaluation with TreeSHAP Diagnostics**
> *Under review.* <!-- TODO: authors, venue and DOI after acceptance -->

Most network intrusion detection (NIDS) papers report 99%+ accuracy on CICIDS2017, but they test on attack types the model has already seen. This repository asks what happens when an attack family is **completely absent from training**. We also ask what happens when the flow-feature extractor changes between training and deployment.

## Main findings

| | |
|---|---|
| **Closed-set performance** | Macro-F1 0.947–0.978. The usual "near-perfect" result. |
| **Unseen family, 1% benign FPR** | Binary XGBoost detects **47.1%** of a held-out family on average. Best union detector (XGB OR kNN): **53.4%**. |
| **Per family** | Web 94.9%, DoS 76.7%, DDoS 63.6%, PortScan 55.2%, Infiltration 27.7%, BruteForce 10.8%, **Botnet 0.7%** |
| **Dedicated novelty scores** | MSP 44.6%, kNN 40.6%, Energy 38.1%, Autoencoder 25.3%, Isolation Forest 14.1%, Mahalanobis 13.9%. None beats the supervised baseline. |
| **Statistics** | Friedman on AUROC: p = 0.19 (no difference). On TPR: p = 0.007, but no pair is significant after Nemenyi correction. |
| **Cross-tool (Java vs Python CICFlowMeter)** | A classifier separates *benign* flows from the two tools with AUROC **1.000** (control: 0.496). Timing features use µs in one tool and s in the other. Autoencoder and kNN flag 100% of benign flows from the new tool. |
| **Class balancing** | No balancing is best (macro-F1 0.958, vs CTGAN 0.920 and SMOTE 0.831). It does not change zero-day detection (MSP AUROC p = 0.93). |
| **TreeSHAP** | Missed zero-day flows have explanations close to benign traffic (cosine 0.67–0.85). Detected flows are far from benign (median ≈ 0.12). |

All numbers come from `results/*.csv` (3 seeds × 7 families).

## Protocol

1. **Data cleaning (CICIDS2017).** Restore the Web-Attack labels (an en-dash encoding bug drops them silently in many pipelines). Drop NaN/inf rows, constant columns, `Destination Port` and duplicate rows. Group the labels into 7 families: DoS, DDoS, PortScan, BruteForce, Web, Botnet, Infiltration.
2. **Leave-one-family-out (LOFO).** For each family *F* and seed ∈ {0, 1, 2}:
   - train on benign traffic plus the other 6 families;
   - set every threshold at **1% FPR on held-out benign validation traffic**, never on attack data;
   - test on disjoint benign traffic, known-family attacks and all flows of *F*.
3. **Detectors compared.** Binary XGBoost p(attack), multi-class XGBoost with MSP and energy scores, Mahalanobis, kNN distance, Isolation Forest, autoencoder, two union detectors (XGB OR kNN, XGB OR AE), and the hybrid rule from our earlier work.
4. **Cross-tool shift.** Train on a custom dataset extracted with the Java CICFlowMeter and test on captures extracted with the Python `cicflowmeter`. The two share 77 features. We run adversarial validation, a per-feature shift analysis, and compare cross-tool with within-tool accuracy.
5. **Balancing.** None, class weights, downsampling + SMOTE, downsampling + CTGAN (with rejection sampling to keep labels correct).
6. **Explanations.** Exact TreeSHAP values from XGBoost (`pred_contribs=True`), comparing missed and detected unseen-family flows.

## Repository layout

```
src/                 the pipeline (run in the order given in run_all.sh)
  common.py          paths, family mapping, shared helpers
  prepare_cicids.py  CICIDS2017 cleaning and family grouping
  prepare_custom.py  custom-dataset harmonisation (snake_case -> Java names, 77 features)
  detectors.py       all novelty scores and thresholding
  run_lofo.py        LOFO experiment (resumable)
  run_custom.py      cross-tool experiment
  run_balancing.py   balancing experiment (trains one CTGAN per fold)
  explain.py         TreeSHAP analysis
  analyze.py         statistical tests + figures
  make_tex.py        writes every number/table used by the paper into paper/generated/
results/             every CSV/JSON quoted in the paper, plus run logs
paper/               LaTeX manuscript (EAI icst class), figures, bibliography
data/                raw and processed data (not in git, see below)
legacy/              earlier exploratory work, NOT valid, see legacy/README.md (not in git)
```

## Reproducing the results

### 1. Environment

Python 3.12. Exact versions are in `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is optional. XGBoost and the autoencoder use it if one is available (all results were produced on a 4 GB GPU).

> The `shap` package is **not** needed: at the time of writing it was broken with numpy 2.x (numba conflict). The SHAP values come straight from XGBoost's `pred_contribs`.

### 2. Data

The data is not in this repository.

- **CICIDS2017:** download the `MachineLearningCVE` CSVs from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html) and put the 8 `*.pcap_ISCX.csv` files in `data/raw/cicids2017/`.
- **Custom cross-tool dataset:** `data/raw/custom/known/` (Java CICFlowMeter) and `data/raw/custom/novel/` (Python cicflowmeter: DDoS, SQLi, XSS, CSRF, LFI/RFI captures). <!-- TODO: availability statement / download link -->

### 3. Run

```bash
./run_all.sh                 # or: PY=/path/to/python ./run_all.sh
```

Approximate run times: LOFO about 40 s per run (21 runs). Balancing about 15 min per fold. Everything else takes minutes.

`run_lofo.py` is resumable: finished runs in `results/lofo_runs.csv` are skipped.

### 4. The manuscript

No number in the paper is typed by hand. `src/make_tex.py` writes them as LaTeX macros (`paper/generated/numbers.tex`) and tables (`paper/generated/tab_*.tex`). If a result changes, rerun `analyze.py` and `make_tex.py`, then rebuild:

```bash
cd paper && latexmk -pdf main.tex
```

## Notes and pitfalls

- When reading the balancing CSVs with pandas, use `keep_default_na=False`. Otherwise the strategy name `"None"` is read as NaN.
- The Java and Python flow extractors give the same feature names but **different units and semantics**. Do not mix them without harmonising first (see `results/custom_feature_shift.csv`).
- The `legacy/` material (hard-coded figures, a Friedman test on simulated scores, train/validation leakage, missing Web-Attack classes) is kept locally only for traceability. It is not used anywhere in the paper.

## Citation


## License

<!-- TODO: choose a license (e.g. MIT for code, CC BY 4.0 for the paper/figures) and add a LICENSE file. -->
CICIDS2017 is distributed by the Canadian Institute for Cybersecurity under its own terms and is not redistributed here.
