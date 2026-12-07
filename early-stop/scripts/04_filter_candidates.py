#!/usr/bin/env python3
"""Apply the candidate filters. Writes data/rows.json (every picked-particle entry)
and data/candidates73.json (entries passing every metadata filter).

Filters, cumulative:
  1. at least one image set whose category contains "picked particles"
  2. at least one linked EMDB map with a reported resolution
  3. a .star or .cs path declared in picked_particles_file_pattern
  4. at least 20,000 particles declared across the picked-particle image sets
"""
import json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
r = json.load(open(os.path.join(D, "raw", "entries.json")))
res = json.load(open(os.path.join(D, "emdb_res.json")))
UNIT = {"KB": 1e-6, "MB": 1e-3, "GB": 1, "TB": 1e3, "PB": 1e6}


def gb(s):
    m = re.match(r"([\d.]+)\s*(\w+)", s or "")
    return float(m[1]) * UNIT.get(m[2].upper(), 0) if m else None


rows = []
for i, v in r.items():
    if "error" in v:
        continue
    sets = v["imagesets"]
    pp = [s for s in sets if "picked particles" in (s.get("category") or "")]
    if not pp:
        continue
    raw = [s for s in sets if (s.get("category") or "").startswith("micrographs")]
    emd = [x for x in (v.get("cross_references") or []) if str(x).startswith("EMD")]
    rs = [res[x] for x in emd if res.get(x)]
    pats = [(s.get("picked_particles_file_pattern") or "").lower() for s in pp]
    rows.append(dict(
        id=i, title=v["title"][:70], gb=gb(v.get("dataset_size")),
        n=sum(s.get("num_images_or_tilt_series") or 0 for s in pp),
        raw=bool(raw), nraw=sum(s.get("num_images_or_tilt_series") or 0 for s in raw),
        star=any(".star" in p or ".cs" in p for p in pats),
        res=min(rs) if rs else None, emd=len(emd), pix=pp[0].get("pixel_width"),
    ))
json.dump(rows, open(os.path.join(D, "rows.json"), "w"))

KEEP = ("name", "category", "directory", "num_images_or_tilt_series", "picked_particles_file_pattern",
        "picked_particles_directory", "micrographs_file_pattern", "data_format")
out = []
for x in sorted((x for x in rows if x["res"] and x["star"] and x["n"] >= 20000),
                key=lambda x: int(x["id"].split("-")[1])):
    v = r[x["id"]]
    out.append(dict(
        id=x["id"], title=v["title"], entry_gb=x["gb"], emdb_res=x["res"],
        emdb=[c for c in v["cross_references"] if str(c).startswith("EMD")],
        imagesets=[{k: s.get(k) for k in KEEP} | {"details": (s.get("details") or "")[:300]} for s in v["imagesets"]],
    ))
json.dump(out, open(os.path.join(D, "candidates73.json"), "w"), indent=1)

n = lambda f: sum(1 for x in rows if f(x))
print("picked-particle entries:", len(rows))
print("with an EMDB resolution:", n(lambda x: x["res"]))
print("and raw micrographs or movies:", n(lambda x: x["res"] and x["raw"]))
print("and a declared .star/.cs:", n(lambda x: x["res"] and x["star"]))
print("and at least 20k particles:", len(out))
