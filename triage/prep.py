import pandas as pd, numpy as np, json
d=pd.read_csv("empiar/e10943_merged.csv")
d["grid"]=d.rlnMicrographName.str.extract(r"(GridSquare_\d+)")[0]
d["keep"]=(d.n_final>0).astype(int)
F=["rlnCtfMaxResolution","rlnCtfFigureOfMerit","rlnCtfAstigmatism","rlnDefocusU","rlnDefocusV","rlnAccumMotionTotal","rlnAccumMotionEarly","rlnAccumMotionLate"]
grids=sorted(d.grid.unique()); rng=np.random.default_rng(7); rng.shuffle(grids)
# hold out grids until ~30% of micrographs
ev=[];n=0
for g in grids:
    if n< 0.3*len(d): ev.append(g); n+=(d.grid==g).sum()
d["split"]=np.where(d.grid.isin(ev),"eval","train")
d.to_csv("data/e10943_all.csv",index=False)
print(d.groupby("split").agg(n=("keep","size"),keep=("keep","mean")))
