"""Build particle sets for a head-to-head triage policy comparison.

Everything in this repository so far is scored against a proxy: AUC against
"did this micrograph contribute a particle." The only measure anyone actually
cares about is the resolution of the map you end up with. This script builds
the inputs for measuring that directly.

Each policy selects a subset of the 1,372 held-out micrographs, and the
particles from those micrographs go into one star file. Run Refine3D on each
and compare the resulting resolution.

    python policies.py --scores results/ctf_ft.csv
    bash refinements/run.sh          # needs RELION and a GPU

Two families of policy:

  NATURAL     each rule as it actually behaves, keeping whatever it keeps.
              Answers "what would this facility rule have cost me."

  BUDGET      every policy truncated to the same particle count, which is
              whatever CTF <= 4 A happens to keep. Resolution depends heavily
              on particle count, so this is the comparison that isolates
              selection quality from how much data survived.

The control that matters is `random`. If a random subset of the same size
reaches the same resolution as the CTF-filtered subset, then the filtering
does nothing and only the particle count was ever the point. That is a real
possible outcome and it would invalidate the premise of every policy here,
including the model's.

`oracle` selects on the true particle yield, which is not available at
collection time. It is the ceiling: no causal policy can beat it, and the gap
between `model` and `oracle` is the headroom left in the problem.
"""
import argparse, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--scores", default="results/ctf_ft.csv",
                help="score CSV from score.py; needs columns k and score")
ap.add_argument("--particles", default="empiar/e10943_extract056.star")
ap.add_argument("--out", default="refinements")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

d = pd.read_csv("data/e10943_all.csv")
ev = d[d.split == "eval"].copy()

# model scores are optional: without them the CTF and random arms still build
if os.path.exists(a.scores):
    sc = pd.read_csv(a.scores)[["k", "score"]]
    ev = ev.merge(sc, on="k", how="left")
    have_model = ev.score.notna().all()
else:
    have_model, ev["score"] = False, np.nan
    print(f"note: {a.scores} not found, skipping the model arm")

BUDGET = int(ev.loc[ev.rlnCtfMaxResolution <= 4, "n_start"].sum())
rng = np.random.default_rng(a.seed)


def truncate_to_budget(sub, budget):
    """Keep micrographs in the given order until the particle budget is spent."""
    cum = sub.n_start.cumsum()
    return sub[cum <= budget]


policies = {}
policies["all"] = ev
policies["ctf6"] = ev[ev.rlnCtfMaxResolution <= 6]
policies["ctf4"] = ev[ev.rlnCtfMaxResolution <= 4]

# budget-matched arms, best-first by each policy's own criterion
policies["ctf_strict_budget"] = truncate_to_budget(
    ev.sort_values("rlnCtfMaxResolution"), BUDGET)
policies["random_budget"] = truncate_to_budget(
    ev.sample(frac=1, random_state=a.seed), BUDGET)
policies["oracle_budget"] = truncate_to_budget(
    ev.sort_values("n_final", ascending=False), BUDGET)
if have_model:
    policies["model_budget"] = truncate_to_budget(
        ev.sort_values("score", ascending=False), BUDGET)

print(f"budget = {BUDGET:,} particles (what CTF <= 4 A keeps)\n")
rows = []
for name, sub in policies.items():
    rows.append({"policy": name, "micrographs": len(sub),
                 "particles": int(sub.n_start.sum()),
                 "reached_map": int(sub.n_final.sum()),
                 "purity": round(sub.n_final.sum() / max(sub.n_start.sum(), 1), 3)})
summary = pd.DataFrame(rows)
print(summary.to_string(index=False))

os.makedirs(a.out, exist_ok=True)
summary.to_csv(f"{a.out}/summary.csv", index=False)

# --- write the particle star subsets ---
if os.path.exists(a.particles):
    import starfile
    print(f"\nreading {a.particles} ...")
    star = starfile.read(a.particles)
    optics, parts = star["optics"], star["particles"]
    key = parts.rlnMicrographName.map(
        lambda s: os.path.basename(s).replace("_EER.mrc", "").replace(".mrc", ""))
    for name, sub in policies.items():
        keep = parts[key.isin(set(sub.k))]
        starfile.write({"optics": optics, "particles": keep},
                       f"{a.out}/{name}.star", overwrite=True)
        print(f"  {name:20} {len(keep):7,} particles -> {a.out}/{name}.star")
else:
    print(f"\nnote: {a.particles} not found. "
          f"Run scripts/fetch_empiar.sh first to write the star subsets.")

# --- driver ---
with open(f"{a.out}/run.sh", "w") as f:
    f.write("""#!/usr/bin/env bash
# One 3D refinement per triage policy. Needs RELION and a GPU.
# EMPIAR-10943 is helical, so this uses relion_refine with helix flags.
# Adjust --angpix, --particle_diameter and the helical parameters to the
# deposited values before running.
set -e
cd "$(dirname "$0")"

ANGPIX=0.85            # CHECK against the deposition
DIAM=200               # particle diameter, A
REF=ref.mrc            # initial model
GPUS=0

for P in """ + " ".join(policies) + """; do
  echo "=== $P ==="
  mkdir -p out_$P
  relion_refine --i $P.star --o out_$P/run \\
    --ref $REF --firstiter_cc --ini_high 20 \\
    --angpix $ANGPIX --particle_diameter $DIAM \\
    --auto_refine --split_random_halves \\
    --flatten_solvent --zero_mask --oversampling 1 \\
    --healpix_order 2 --auto_local_healpix_order 4 \\
    --offset_range 5 --offset_step 2 \\
    --sym C1 --norm --scale --j 8 --gpu $GPUS \\
    --helix --helical_outer_diameter $DIAM \\
    2>&1 | tee out_$P/refine.log
done

echo
echo "final resolutions:"
for P in """ + " ".join(policies) + """; do
  R=$(grep -h "Final resolution" out_$P/run_*.star 2>/dev/null | tail -1)
  printf "  %-20s %s\\n" "$P" "${R:-see out_$P/refine.log}"
done
""")
os.chmod(f"{a.out}/run.sh", 0o755)
print(f"\nwrote {a.out}/run.sh and {a.out}/summary.csv")
print("\nThe comparison to report is resolution per policy at a matched particle")
print("budget. If random_budget matches ctf_strict_budget, the filter does nothing.")
