"""Labels and splits for EMPIAR-10943.

Two targets:
  keep  (binary)   did the micrograph contribute any particle to Refine3D/job104
  band  (ordinal)  how many: none / low (1-25) / medium (26-100) / high (>100)

The binary label is nearly degenerate here. 1,652 of 4,000 micrographs had
nothing picked at all, and among those that did, median retention is 1.00.
Almost everything picked survives, so "did it contribute" is close to "was
anything picked". The count is where the information is.

Three splits, all by grid square so no hole is learned from its neighbours:
  train  model fitting
  calib  threshold selection only, never scored
  eval   held out
"""
import pandas as pd, numpy as np

BANDS = ["none", "low", "medium", "high"]
EDGES = [-1, 0, 25, 100, 10**9]

# Small train squares reserved for picking decision thresholds.
CALIB_SQUARES = ["GridSquare_11149300", "GridSquare_11149447",
                 "GridSquare_11149073", "GridSquare_11149441"]

d = pd.read_csv("empiar/e10943_merged.csv")
d["grid"] = d.rlnMicrographName.str.extract(r"(GridSquare_\d+)")[0]
d["keep"] = (d.n_final > 0).astype(int)
d["band"] = pd.cut(d.n_final, bins=EDGES, labels=BANDS)
d["band_idx"] = d.band.cat.codes

grids = sorted(d.grid.unique())
rng = np.random.default_rng(7); rng.shuffle(grids)
ev, n = [], 0
for g in grids:
    if n < 0.3 * len(d):
        ev.append(g); n += (d.grid == g).sum()

d["split"] = np.where(d.grid.isin(ev), "eval",
             np.where(d.grid.isin(CALIB_SQUARES), "calib", "train"))
d.to_csv("data/e10943_all.csv", index=False)

print(d.groupby("split").agg(n=("keep", "size"), keep_rate=("keep", "mean")).round(3))
print()
print(pd.crosstab(d.split, d.band).reindex(columns=BANDS))
print()
print("median CTF fit by band:")
print(d.groupby("band", observed=True).rlnCtfMaxResolution.median().reindex(BANDS).round(2))
