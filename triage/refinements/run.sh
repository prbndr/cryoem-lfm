#!/usr/bin/env bash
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

for P in all ctf6 ctf4 ctf_strict_budget random_budget oracle_budget; do
  echo "=== $P ==="
  mkdir -p out_$P
  relion_refine --i $P.star --o out_$P/run \
    --ref $REF --firstiter_cc --ini_high 20 \
    --angpix $ANGPIX --particle_diameter $DIAM \
    --auto_refine --split_random_halves \
    --flatten_solvent --zero_mask --oversampling 1 \
    --healpix_order 2 --auto_local_healpix_order 4 \
    --offset_range 5 --offset_step 2 \
    --sym C1 --norm --scale --j 8 --gpu $GPUS \
    --helix --helical_outer_diameter $DIAM \
    2>&1 | tee out_$P/refine.log
done

echo
echo "final resolutions:"
for P in all ctf6 ctf4 ctf_strict_budget random_budget oracle_budget; do
  R=$(grep -h "Final resolution" out_$P/run_*.star 2>/dev/null | tail -1)
  printf "  %-20s %s\n" "$P" "${R:-see out_$P/refine.log}"
done
