"""Zero-shot d1 over the raw power spectrum.

The question this answers: the triage task returns a bounded answer and needs a
calibrated probability, not fluent text, so it is a decision-model task rather
than a generative one. Every earlier run here fine-tuned a generative model on
eight scalars distilled from the spectrum. This one trains nothing and reads
the spectrum itself.

Protocol matches score.py: AUC on eval, and the decision threshold for balanced
accuracy picked on the calib split, never on eval. Baselines are recomputed on
the same subsample so the comparison is like for like.

Writes a row per micrograph as it goes, so a killed run is still usable.
"""
import argparse, os, csv, time
import numpy as np, pandas as pd, torch
from PIL import Image
from transformers import AutoModel
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/d1-2B")
ap.add_argument("--png", default="empiar/png")
ap.add_argument("--out", default="results/d1_zs.csv")
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--n", type=int, help="cap rows, for a smoke test")
a = ap.parse_args()

torch.set_num_threads(os.cpu_count() or 4)

# What a cryo-EM operator actually looks at. The rings are the signal: their
# spacing is defocus, their ellipticity is astigmatism, and how far out they
# survive before noise takes over is the resolution estimate that
# rlnCtfMaxResolution compresses into one number.
QUESTIONS = {
    "usable": {
        "type": "noul",
        "instructions": (
            "This is a CTF power spectrum from a single cryo-electron microscopy "
            "micrograph. Concentric Thon rings radiating from the centre mean good "
            "signal; they fade into noise at the resolution limit of the image. "
            "Will this micrograph contribute usable particles to a high-resolution "
            "reconstruction?"
        ),
    },
    "ring_extent": {
        "type": "score",
        "instructions": (
            "How far out from the centre do the concentric rings stay visible "
            "before dissolving into noise?"
        ),
        "criteria": ["barely leaves the centre", "part way out", "most of the way out",
                     "clear to the edge"],
    },
    "astigmatic": {
        "type": "noul",
        "instructions": "Are the rings noticeably elliptical rather than circular?",
    },
    "artifact": {
        "type": "noul",
        "instructions": (
            "Does the spectrum show strong non-ring artifacts: a bright cross, "
            "streaks, or a bright off-centre spot?"
        ),
    },
}

d = pd.read_csv("data/e10943_all.csv")
d["png"] = (d.rlnCtfImage.str.split(":").str[0].str.split("/").str[-1]
            .str.replace(".ctf", ".png", regex=False))
d["path"] = a.png + "/" + d.png
d = d[d.path.map(os.path.exists) & d.split.isin(["eval", "calib"])].copy()
if a.n:
    d = d.groupby("split", group_keys=False).head(a.n // 2)
print(f"scoring {len(d)} spectra: {d.split.value_counts().to_dict()}", flush=True)

done = set()
if os.path.exists(a.out):
    done = set(pd.read_csv(a.out).png)
    print(f"resuming, {len(done)} already scored", flush=True)

dtype = getattr(torch, a.dtype)
print(f"loading {a.model} as {a.dtype} on cpu", flush=True)
t0 = time.time()
model = AutoModel.from_pretrained(a.model, trust_remote_code=True, dtype=dtype)
model.eval()
print(f"loaded in {time.time()-t0:.0f}s", flush=True)

cols = ["png", "split", "keep", "band_idx", "p_usable", "ring_extent", "p_astig", "p_artifact", "ms"]
new = not os.path.exists(a.out)
f = open(a.out, "a", newline="")
w = csv.writer(f)
if new:
    w.writerow(cols)

for i, (_, r) in enumerate(d.iterrows()):
    if r.png in done:
        continue
    try:
        img = Image.open(r.path).convert("RGB")
        t = time.time()
        with torch.no_grad():
            out = model.system_one(None, QUESTIONS, media=[img])
        ms = (time.time() - t) * 1000
        ans = out["answers"]
        w.writerow([r.png, r.split, r.keep, r.band_idx,
                    ans["usable"]["noul"], ans["ring_extent"].get("score"),
                    ans["astigmatic"]["noul"], ans["artifact"]["noul"], round(ms)])
        f.flush()
    except Exception as e:
        print(f"  {r.png}: {type(e).__name__}: {str(e)[:90]}", flush=True)
        continue
    if (i + 1) % 25 == 0:
        print(f"  {i+1}/{len(d)}  {ms:.0f}ms/decision", flush=True)
f.close()

# ---- report ----
s = pd.read_csv(a.out)
ev, cal = s[s.split == "eval"], s[s.split == "calib"]
if len(ev) < 20 or len(cal) < 10:
    print("\nnot enough scored rows to report yet")
    raise SystemExit

# threshold picked on calib, applied to eval. Never tuned on eval.
grid = np.linspace(0.01, 0.99, 99)
thr = max(grid, key=lambda t: balanced_accuracy_score(cal.keep, cal.p_usable >= t))

auc = roc_auc_score(ev.keep, ev.p_usable)
bal = balanced_accuracy_score(ev.keep, ev.p_usable >= thr)

# incumbent, recomputed on exactly these rows: lower CtfMaxResolution is better,
# so negate it to score in the same direction.
ref = d.set_index("png")
m = ev.png.map(ref.rlnCtfMaxResolution)
auc_ctf = roc_auc_score(ev.keep, -m)

print(f"\n--- d1 zero-shot, no training, n={len(ev)} eval / {len(cal)} calib ---")
print(f"d1 p(usable)          AUC {auc:.3f}   bal acc {bal:.3f}  (threshold {thr:.2f} from calib)")
print(f"CtfMaxResolution      AUC {auc_ctf:.3f}   same rows, the incumbent heuristic")
print(f"median latency        {s.ms.median():.0f} ms/decision on cpu")
print(f"\nreference, full eval split from earlier runs:")
print(f"  published CTF cutoff  AUC 0.445")
print(f"  trees on 8 scalars    AUC 0.686   bal acc 0.617   (trained)")
print(f"  LFM2-350M + LoRA      AUC 0.570   bal acc 0.560   (trained)")
print(f"\ndiagnostics, mean over eval: astig {ev.p_astig.mean():.2f}  "
      f"artifact {ev.p_artifact.mean():.2f}  ring_extent {ev.ring_extent.mean():.2f}")
if ev.p_usable.std() < 0.02:
    print("\nWARNING: p(usable) is nearly constant. The model is probably not "
          "reading the image; check the rendering before believing the AUC.")
