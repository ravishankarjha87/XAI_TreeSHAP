#!/usr/bin/env bash
# Reproduce every number and figure in the paper from the raw CSVs.
set -euo pipefail
PY=${PY:-python}
cd "$(dirname "$0")/src"
$PY -W ignore prepare_cicids.py
$PY -W ignore prepare_custom.py
$PY -W ignore run_lofo.py          # ~20-40 min on a 4 GB GPU
$PY -W ignore run_custom.py
$PY -W ignore run_balancing.py     # trains one CTGAN per fold
$PY -W ignore explain.py
$PY -W ignore analyze.py
cd ../paper && latexmk -pdf -interaction=nonstopmode main.tex
