import starfile, os, sys, pandas as pd
key=lambda s: os.path.basename(s).replace("_EER.mrc","").replace(".mrc","")
def build(e, start, final):
    c=starfile.read(f"{e}_ctf.star")["micrographs"]; m=starfile.read(f"{e}_motion.star")["micrographs"]
    c["k"]=c.rlnMicrographName.map(key); m["k"]=m.rlnMicrographName.map(key)
    d=c.merge(m[["k","rlnAccumMotionTotal","rlnAccumMotionEarly","rlnAccumMotionLate"]],on="k")
    a=starfile.read(start)["particles"].rlnMicrographName.map(key).value_counts()
    f=starfile.read(final)["particles"].rlnMicrographName.map(key).value_counts()
    d["n_start"]=d.k.map(a).fillna(0).astype(int); d["n_final"]=d.k.map(f).fillna(0).astype(int)
    d["dataset"]=e; return d
e=sys.argv[1]; d=build(e, sys.argv[2], sys.argv[3]); d.to_csv(f"{e}_merged.csv",index=False)
cols=["rlnCtfMaxResolution","rlnCtfFigureOfMerit","rlnCtfAstigmatism","rlnDefocusU","rlnAccumMotionTotal","rlnAccumMotionEarly"]
s=d[d.n_start>0].copy(); s["ret"]=s.n_final/s.n_start
print(e, len(d), "with picks", len(s), "zero final", (s.n_final==0).sum())
print(s.ret.describe().round(3).to_dict())
print(s[cols+["ret"]].corr(method="spearman")["ret"].round(3))
