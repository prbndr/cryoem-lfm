#!/usr/bin/env bash
# Fetch CtfFind power spectra for a stratified sample of the eval and calib
# splits. The first fetch walked the file list in order, so every spectrum we
# already hold is in train, which is the one split we cannot score on.
#
# 300 eval + 150 calib, sampled within grid square so the class balance and the
# grid structure survive. ~1.05MB each, ~470MB total.
cd "$(dirname "$0")"
BASE=https://ftp.ebi.ac.uk/empiar/world_availability/10943/data

python3 -I - <<'PY'
import pandas as pd
d = pd.read_csv("data/e10943_all.csv")
d["path"] = d.rlnCtfImage.str.replace(":mrc", "", regex=False)
out = []
for split, n in (("eval", 300), ("calib", 150)):
    sub = d[d.split == split]
    # proportional by grid square, so no square dominates the sample
    frac = n / len(sub)
    s = sub.groupby("grid", group_keys=False).apply(
        lambda g: g.sample(max(1, round(len(g) * frac)), random_state=0)
    )
    out.append(s)
    print(f"{split}: {len(s)} of {len(sub)}, keep rate {s.keep.mean():.3f}")
sel = pd.concat(out)
sel.path.to_csv("empiar/ps_eval_paths.txt", index=False, header=False)
print("total:", len(sel))
PY

mkdir -p empiar/ps
for pass in 1 2 3; do
  echo "--- pass $pass, have $(ls empiar/ps | wc -l) ---"
  : > empiar/ps_eval_fail.txt
  xargs -P 3 -I{} sh -c '
    out="empiar/ps/$(basename {})"
    [ -s "$out" ] || curl -sf --retry 4 --retry-delay 2 --retry-all-errors \
      --max-time 180 -o "$out" "'"$BASE"'/{}" || { rm -f "$out"; echo "{}" >> empiar/ps_eval_fail.txt; }
  ' < empiar/ps_eval_paths.txt
  [ -s empiar/ps_eval_fail.txt ] || break
  cp empiar/ps_eval_fail.txt empiar/ps_eval_paths.txt
done
echo "have now: $(ls empiar/ps | wc -l)"
du -sh empiar/ps
