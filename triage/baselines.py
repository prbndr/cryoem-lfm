"""Threshold baselines on the held-out split.

Compares the CTF/motion cutoffs that shipped on-the-fly QC pipelines use as
defaults against the outcome label (did this micrograph contribute particles
to the final deposited refinement).

Reference thresholds:
  Bartesaghi-style unattended pipeline, Acta Cryst D 2026:
      CTF fit resolution <= 6 A, total drift <= 45 A, max frame shift <= 10 A
  Commonly used facility rule of thumb:
      CTF fit resolution <= 4 A, total motion <= 20 A
"""
import pandas as pd, numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

d = pd.read_csv("data/e10943_all.csv")
ev = d[d.split == "eval"]
y = ev.keep.values
print(f"held out: {len(ev)} micrographs, {y.mean():.1%} contributed\n")

print("median CTF fit resolution")
print(f"  contributed      {ev[ev.keep==1].rlnCtfMaxResolution.median():.2f} A")
print(f"  did not          {ev[ev.keep==0].rlnCtfMaxResolution.median():.2f} A")
print(f"  AUC treating lower-is-better: {roc_auc_score(y, -ev.rlnCtfMaxResolution):.3f}")
print("  (below 0.5 means the conventional ranking is inverted)\n")

print("CTF fit resolution cutoff")
for t in [3, 4, 5, 6, 8, 10]:
    p = ev.rlnCtfMaxResolution <= t
    print(f"  <= {t:2} A   passes {p.mean():6.1%}   bal.acc {balanced_accuracy_score(y, p):.3f}")

print("\ntotal motion cutoff")
for t in [5, 10, 20, 45]:
    p = ev.rlnAccumMotionTotal <= t
    print(f"  <= {t:2} A   passes {p.mean():6.1%}   bal.acc {balanced_accuracy_score(y, p):.3f}")

print("\ncombined rules")
for name, p in [
    ("facility rule   (CTF<=4, motion<=20)", (ev.rlnCtfMaxResolution <= 4) & (ev.rlnAccumMotionTotal <= 20)),
    ("published default (CTF<=6, motion<=45)", (ev.rlnCtfMaxResolution <= 6) & (ev.rlnAccumMotionTotal <= 45)),
]:
    print(f"  {name}   passes {p.mean():6.1%}   bal.acc {balanced_accuracy_score(y, p):.3f}")
