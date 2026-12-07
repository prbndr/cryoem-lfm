#!/usr/bin/env python3
"""Fetch the reported resolution of every EMDB map linked from a picked-particle
EMPIAR entry. Writes data/emdb_res.json (EMDB id -> resolution in Angstrom or null)."""
import concurrent.futures as cf, json, os, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
r = json.load(open(os.path.join(ROOT, "data", "raw", "entries.json")))
ids = sorted({
    x
    for v in r.values() if "error" not in v
    and any("picked particles" in (s.get("category") or "") for s in v.get("imagesets", []))
    for x in (v.get("cross_references") or []) if str(x).startswith("EMD")
})


def get(i):
    try:
        d = json.load(urllib.request.urlopen(f"https://www.ebi.ac.uk/emdb/api/entry/{i}", timeout=60))
        res = d["structure_determination_list"]["structure_determination"][0]["image_processing"][0]["final_reconstruction"]["resolution"]
        return i, float(res["valueOf_"])
    except Exception:
        return i, None


with cf.ThreadPoolExecutor(8) as ex:
    out = dict(ex.map(get, ids))
json.dump(out, open(os.path.join(ROOT, "data", "emdb_res.json"), "w"))
print(len(out), "maps,", sum(v is not None for v in out.values()), "with a resolution")
