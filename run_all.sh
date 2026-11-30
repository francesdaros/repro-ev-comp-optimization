#!/usr/bin/env bash
# Runs all the notebooks, in order (01, 02, ...), and saves their outputs in place.
# The figures go to results/figures/ and the tables to results/tables/.
# Usage, from any folder: bash run_all.sh
set -euo pipefail

cd "$(dirname "$0")"   # repository root

for nb in notebooks/[0-9][0-9]-*.ipynb; do
    echo "=== $nb"
    jupyter nbconvert --to notebook --execute --inplace "$nb"
done

echo "Done: all the notebooks ran without errors."