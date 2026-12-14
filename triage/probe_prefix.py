"""Linear probe on d1's frozen vision representation.

Cheap diagnostic, and sharper than it looks. The zero-shot run told us d1
cannot answer the question. It did not tell us whether the information is
absent from the representation or merely unreachable through the prompt.

A probe separates those. Fit a linear classifier on the frozen prefix
embeddings: if it beats the incumbent, the signal is in there and the
zero-shot failure was a task-framing problem. If it does not, the SigLIP2
tower genuinely does not encode Thon ring decay, and LoRA has to reshape the
representation rather than just read it.

Same protocol as everything else: fit on train, threshold on calib, report
on eval.
"""
import argparse, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="cache/prefix")
ap.add_argument("--out", default="results/d1_probe.json")
ap.add_argument("--pool", default="mean", choices=["mean", "meanmax"])
a = ap.parse_args()

d = pd.read_csv("data/e10943_all.csv")
d["png"] = (d.rlnCtfImage.str.split(":").str[0].str.split("/").str[-1]
            .str.replace(".ctf", ".png", regex=False))
d["npy"] = a.cache + "/" + d.png.str.replace(".png", ".npy", regex=False)
d = d[d.npy.map(os.path.exists)].copy()

def feats(frame):
    out = []
    for p in frame.npy:
        x = np.load(p).astype(np.float32)          # [256, 1024]
        out.append(np.concatenate([x.mean(0), x.max(0)]) if a.pool == "meanmax" else x.mean(0))
    return np.stack(out)

tr, ca, ev = (d[d.split == s].reset_index(drop=True) for s in ("train", "calib", "eval"))
print(f"train {len(tr)} (keep {tr.keep.mean():.3f})  calib {len(ca)}  eval {len(ev)}", flush=True)
Xtr, Xca, Xev = feats(tr), feats(ca), feats(ev)
print(f"feature dim {Xtr.shape[1]}", flush=True)

rows = {}
for C in (0.001, 0.01, 0.1, 1.0):
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
    clf.fit(Xtr, tr.keep)
    pc, pe = clf.predict_proba(Xca)[:, 1], clf.predict_proba(Xev)[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    thr = max(grid, key=lambda t: balanced_accuracy_score(ca.keep, pc >= t))
    rows[C] = {"C": C, "calib_auc": roc_auc_score(ca.keep, pc),
               "eval_auc": roc_auc_score(ev.keep, pe),
               "eval_bal_acc": balanced_accuracy_score(ev.keep, pe >= thr),
               "threshold": float(thr), "p_sd": float(pe.std())}
    r = rows[C]
    print(f"  C={C:<6} calib AUC {r['calib_auc']:.3f} | eval AUC {r['eval_auc']:.3f}  "
          f"bal acc {r['eval_bal_acc']:.3f}  (thr {r['threshold']:.2f})", flush=True)

best = max(rows.values(), key=lambda r: r["calib_auc"])      # selected on calib, never eval
ref = {"published CTF cutoff": 0.445, "CtfMaxResolution on these rows": 0.455,
       "trees on 8 scalars": 0.686, "LFM2-350M + LoRA on 8 scalars": 0.570,
       "d1-2B zero-shot on the spectrum": 0.462}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"all": list(rows.values()), "best_by_calib": best, "reference": ref},
          open(a.out, "w"), indent=2)

print(f"\nselected on calib: C={best['C']}  ->  eval AUC {best['eval_auc']:.3f}  "
      f"bal acc {best['eval_bal_acc']:.3f}")
print("reference: " + " | ".join(f"{k} {v}" for k, v in ref.items()))
