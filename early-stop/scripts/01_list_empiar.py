#!/usr/bin/env python3
"""List every EMPIAR entry id through the EBI Search API. Writes data/raw/all.json."""
import json, os, urllib.parse, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "raw", "all.json")
BASE = "https://www.ebi.ac.uk/ebisearch/ws/rest/empiar?"

out, start = [], 0
while True:
    q = {"query": "EMPIAR*", "size": 100, "start": start, "format": "json",
         "fields": "name,dataset_size,dataset_size_unit,release_date"}
    d = json.load(urllib.request.urlopen(BASE + urllib.parse.urlencode(q), timeout=60))
    if not d["entries"]:
        break
    out += d["entries"]
    start += 100
    if start >= d["hitCount"]:
        break
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"))
print(len(out), "entries")
