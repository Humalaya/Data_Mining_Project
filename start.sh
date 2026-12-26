#!/usr/bin/env bash
# Runs the whole pipeline in order (01 -> 05). On the first run it also creates .venv and installs the packages.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
    .venv/bin/pip install pandas scikit-learn matplotlib
fi

for s in 01_preprocessing 02_feature_selection 03_classification 04_clustering 05_extension; do
    echo "=== $s ($(date +%H:%M:%S)) ==="
    .venv/bin/python -u "scripts/$s.py"
done
echo "=== done ($(date +%H:%M:%S)) ==="
