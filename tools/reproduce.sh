#!/usr/bin/env bash
# Rerun the checks and evaluations from the shipped profiles in data/outputs/dataset-2021-2024/data.
# Usage: tools/reproduce.sh [--full]
#   default  unit tests, thesis-protocol replication, explainability, CLASS training
#   --full   also the benchmarks that need torch (CPU) and aeon
# Every report records its command, package versions, code and data hashes under "provenance".
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python=$(cd "$(dirname "${PYTHON:-.venv/bin/python}")" && pwd)/$(basename "${PYTHON:-.venv/bin/python}")
data=data/outputs/dataset-2021-2024/data
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
export PYTHONHASHSEED=0

step() { printf '\n== %s\n' "$*"; }

step "Unit tests"
(cd tools && for test in test_*.py; do "$python" -m unittest "${test%.py}"; done)

step "Thesis protocol replication"
"$python" tools/replicate-thesis-protocol.py --dataset "$data"

step "Explainability: grouped permutation importance"
"$python" tools/explain-class.py --dataset "$data"

step "CLASS ensemble, 71 h x 50 m inputs"
"$python" tools/train-mpn.py --task classification --balance none \
  --dataset "$data" --output-dir data/outputs/class-validation/particles-71x50

if [[ "${1:-}" == "--full" ]]; then
  step "Additional models (aeon)"
  "$python" tools/benchmark-class.py --dataset "$data"
  step "Thesis-inspired KNN / CNN benchmark (torch)"
  "$python" tools/benchmark-thesis-class.py --dataset "$data"
  step "Elevated-class screening (aeon)"
  "$python" tools/evaluate-class-screening.py --dataset "$data" --minirocket
fi
step "Done"
