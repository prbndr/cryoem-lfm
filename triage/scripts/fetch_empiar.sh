#!/usr/bin/env bash
# Fetch the RELION metadata for EMPIAR-10943 used to build the labels.
# Total ~300 MB. Particle stacks and micrographs are NOT needed.
set -euo pipefail
BASE="https://ftp.ebi.ac.uk/empiar/world_availability/10943/data"
mkdir -p empiar
cd empiar

# CTF estimation and motion correction per micrograph
curl -fL -o e10943_ctf.star    "$BASE/CtfFind/job003/micrographs_ctf.star"
curl -fL -o e10943_motion.star "$BASE/MotionCorr/job002/corrected_micrographs.star"

# Particle sets: after extraction, and in the final deposited refinement
curl -fL -o e10943_extract056.star "$BASE/Extract/job056/particles.star"
curl -fL -o e10943_final.star      "$BASE/Refine3D/job104/run_data.star"

echo "Done. Now run:"
echo "  python merge.py e10943 empiar/e10943_extract056.star empiar/e10943_final.star"
echo "  python prep.py"
