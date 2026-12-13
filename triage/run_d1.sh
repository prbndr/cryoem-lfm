#!/usr/bin/env bash
# Wait for the eval/calib power spectra to land, render them, then score d1
# zero-shot over the images. Resumable: score_d1.py skips rows already written.
cd "$(dirname "$0")"

# let the fetch finish if it is still going
while pgrep -f fetch_ps_eval >/dev/null; do sleep 30; done
echo "=== fetch done, $(ls empiar/ps | wc -l) spectra ==="

python3 -I ps_to_png.py
echo "=== scoring ==="
python3 -I score_d1.py --model models/d1-2B --out results/d1_zs.csv
echo DONE
