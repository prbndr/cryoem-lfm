"""Cache d1-omni's image prefix embeddings for every power spectrum.

The vision tower is frozen in the LoRA run that follows, so its output is a
constant per micrograph. Computing it once turns each training step from a
full vision forward into a short text forward, which is what makes this
tractable on two CPU cores.

512x512 in -> one crop -> 16x16 = 256 prefix embeddings at the text width.
"""
import argparse, os, time
import numpy as np, pandas as pd, torch
from PIL import Image
from transformers import AutoModel

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/d1-omni-600M")
ap.add_argument("--png", default="empiar/png")
ap.add_argument("--out", default="cache/prefix")
ap.add_argument("--n", type=int)
a = ap.parse_args()

torch.set_num_threads(os.cpu_count() or 2)
os.makedirs(a.out, exist_ok=True)

d = pd.read_csv("data/e10943_all.csv")
d["png"] = (d.rlnCtfImage.str.split(":").str[0].str.split("/").str[-1]
            .str.replace(".ctf", ".png", regex=False))
d["path"] = a.png + "/" + d.png
d = d[d.path.map(os.path.exists)].copy()
if a.n:
    d = d.head(a.n)
print(f"{len(d)} spectra: {d.split.value_counts().to_dict()}", flush=True)

model = AutoModel.from_pretrained(a.model, trust_remote_code=True, dtype=torch.float32)
model.eval()
print("loaded", flush=True)

t0, done, skipped = time.time(), 0, 0
for i, (_, r) in enumerate(d.iterrows()):
    dst = os.path.join(a.out, r.png.replace(".png", ".npy"))
    if os.path.exists(dst):
        skipped += 1
        continue
    try:
        with torch.no_grad():
            p = model.vision([Image.open(r.path).convert("RGB")])
        np.save(dst, p[0].to(torch.float16).numpy())
        done += 1
    except Exception as e:
        print(f"  {r.png}: {type(e).__name__}: {str(e)[:90]}", flush=True)
    if done and done % 25 == 0:
        print(f"  {done} cached, {(time.time()-t0)/done:.2f}s each", flush=True)
print(f"done: {done} cached, {skipped} already present", flush=True)
