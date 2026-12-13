"""Render CtfFind power spectra to PNG so a vision model can read them.

The .ctf files are 512x512 float32 MRC. The signal is the Thon rings: their
spacing gives defocus, their ellipticity gives astigmatism, and how far out
they stay visible before dissolving into noise is what rlnCtfMaxResolution
compresses into one number. That compression is the thing under test, so the
rendering must not throw the rings away.

Percentile clipping rather than min/max, because a few hot pixels near the
origin otherwise flatten everything else to black.
"""
import argparse, os, glob
import numpy as np, mrcfile
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="empiar/ps")
ap.add_argument("--dst", default="empiar/png")
ap.add_argument("--lo", type=float, default=1.0, help="low clip percentile")
ap.add_argument("--hi", type=float, default=99.5, help="high clip percentile")
ap.add_argument("--size", type=int, default=512)
a = ap.parse_args()

os.makedirs(a.dst, exist_ok=True)
files = sorted(glob.glob(os.path.join(a.src, "*.ctf")))
done = skipped = bad = 0

for f in files:
    out = os.path.join(a.dst, os.path.basename(f).replace(".ctf", ".png"))
    if os.path.exists(out):
        skipped += 1
        continue
    try:
        with mrcfile.open(f, permissive=True) as m:
            x = np.asarray(m.data, dtype=np.float32)
    except Exception:
        continue
    x = np.squeeze(x)
    if x.ndim != 2 or min(x.shape) < 16:
        # truncated or partial download; drop it rather than render garbage
        bad += 1
        os.remove(f)
        continue
    lo, hi = np.percentile(x, [a.lo, a.hi])
    if hi <= lo:
        continue
    x = np.clip((x - lo) / (hi - lo), 0, 1)
    img = Image.fromarray((x * 255).astype(np.uint8), mode="L").convert("RGB")
    if a.size != img.size[0]:
        img = img.resize((a.size, a.size), Image.BILINEAR)
    img.save(out, optimize=True)
    done += 1

print(f"converted {done}, had {skipped}, dropped {bad} truncated, total png {len(os.listdir(a.dst))}")
