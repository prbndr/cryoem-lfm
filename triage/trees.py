"""Gradient-boosted trees on the same features, as the non-LLM reference.

Fits both tasks so the language model has something to be compared against
on equal footing: binary keep/reject, and the four-way yield band.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
from fmt import BANDS

F = ["rlnCtfMaxResolution", "rlnCtfFigureOfMerit", "rlnCtfAstigmatism", "rlnDefocusU",
     "rlnDefocusV", "rlnAccumMotionTotal", "rlnAccumMotionEarly", "rlnAccumMotionLate"]

d = pd.read_csv("data/e10943_all.csv")
tr, cal, ev = (d[d.split == s] for s in ("train", "calib", "eval"))
print(f"train {len(tr)}  calib {len(cal)}  eval {len(ev)}\n")

# --- binary ---
m = HistGradientBoostingClassifier(random_state=0).fit(tr[F], tr.keep)
p_cal, p_ev = m.predict_proba(cal[F])[:, 1], m.predict_proba(ev[F])[:, 1]
grid = np.linspace(0.05, 0.95, 181)
thr = max(grid, key=lambda t: balanced_accuracy_score(cal.keep, p_cal > t))
print("BINARY keep/reject")
print(f"  AUC                            {roc_auc_score(ev.keep, p_ev):.3f}")
print(f"  bal.acc @ calibrated thr {thr:.2f}  {balanced_accuracy_score(ev.keep, p_ev > thr):.3f}")
print(f"  bal.acc @ 0.50                 {balanced_accuracy_score(ev.keep, p_ev > 0.5):.3f}")

# --- four-way band ---
mb = HistGradientBoostingClassifier(random_state=0).fit(tr[F], tr.band_idx)
P = mb.predict_proba(ev[F])
exp_band = (P * np.arange(4)).sum(1)          # expected yield, continuous
pred = P.argmax(1)
print("\nBAND none/low/medium/high")
print(f"  4-way accuracy                 {accuracy_score(ev.band_idx, pred):.3f}")
print(f"  within one band                {(abs(ev.band_idx.values - pred) <= 1).mean():.3f}")
print(f"  AUC (keep vs expected yield)   {roc_auc_score(ev.keep, exp_band):.3f}")
print(f"  Spearman(expected, true band)  {pd.Series(exp_band).corr(ev.band_idx.reset_index(drop=True), method='spearman'):.3f}")

imp = pd.Series(
    HistGradientBoostingClassifier(random_state=0).fit(tr[F], tr.band_idx).feature_importances_
    if hasattr(HistGradientBoostingClassifier(), "feature_importances_") else np.zeros(len(F)), index=F)
from sklearn.inspection import permutation_importance
pi = permutation_importance(mb, ev[F], ev.band_idx, n_repeats=5, random_state=0, n_jobs=1)
print("\n  permutation importance (band task):")
for f, v in sorted(zip(F, pi.importances_mean), key=lambda x: -x[1]):
    print(f"    {f:26} {v:+.4f}")
