#!/usr/bin/env bash
# Fetch CtfFind power spectra for every micrograph in the dataset.
# ~1.05MB each (512x512 float32 + MRC header), 4000 files, ~4.2GB.
# These are what rlnCtfMaxResolution compresses into a single number.
# EBI rate-limits, so keep concurrency low and retry.
cd "$(dirname "$0")"
BASE=https://ftp.ebi.ac.uk/empiar/world_availability/10943/data
[ -s empiar/ps_paths.txt ] || python3 -I -c "
import pandas as pd
d = pd.read_csv('data/e10943_all.csv')
d.rlnCtfImage.str.replace(':mrc','',regex=False).to_csv('empiar/ps_paths.txt', index=False, header=False)
"
mkdir -p empiar/ps; : > empiar/ps_fail.txt
for pass in 1 2 3; do
  echo "--- pass $pass, have $(ls empiar/ps | wc -l) ---"
  : > empiar/ps_fail.txt
  xargs -P 3 -I{} sh -c '
    out="empiar/ps/$(basename {})"
    [ -s "$out" ] || curl -sf --retry 4 --retry-delay 2 --retry-all-errors \
      --max-time 180 -o "$out" "'"$BASE"'/{}" || { rm -f "$out"; echo "{}" >> empiar/ps_fail.txt; }
  ' < empiar/ps_paths.txt
  [ -s empiar/ps_fail.txt ] || break
  cp empiar/ps_fail.txt empiar/ps_paths_retry.txt
done
echo "fetched: $(ls empiar/ps | wc -l) of $(wc -l < empiar/ps_paths.txt)"
echo "failed:  $(wc -l < empiar/ps_fail.txt)"
du -sh empiar/ps
