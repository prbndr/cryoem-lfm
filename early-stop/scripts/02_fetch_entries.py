#!/usr/bin/env python3
"""Fetch the full EMPIAR API record for every entry. Writes data/raw/entries.json.

The EBI Search index does not carry image-set categories or EMDB links, so each
entry record is fetched from the EMPIAR API (8 requests at a time).
"""
import concurrent.futures as cf, json, os, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
ids = [e["id"] for e in json.load(open(os.path.join(RAW, "all.json")))]


def get(i):
    err = ""
    for _ in range(3):
        try:
            url = f"https://www.ebi.ac.uk/empiar/api/entry/{i}/"
            return i, json.load(urllib.request.urlopen(url, timeout=60))[i]
        except Exception as ex:
            err = str(ex)
    return i, {"error": err}


with cf.ThreadPoolExecutor(8) as ex:
    res = dict(ex.map(get, ids))
json.dump(res, open(os.path.join(RAW, "entries.json"), "w"))
print(len(res), "fetched,", sum(1 for v in res.values() if "error" in v), "errors")
