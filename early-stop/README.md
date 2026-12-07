# cryoem-early-stop-sandbox

Can the first few thousand particles of a cryo-EM session tell you how the session will end?

This repo is the prep work for testing that on public data: picking the datasets and
working out how to fetch only their earliest particles. The test itself has not been run.

## Plan

1. Take EMPIAR entries with deposited particles and a linked EMDB resolution.
2. Recover collection order from the micrograph names.
3. Run 2D classification on the first 2k, 5k, 10k and 20k particles.
4. Check whether early class quality tracks final resolution better than particle count does.

Steps 1 and 2 are done. Steps 3 and 4 are not.

## Datasets

Pulled 2026-12-01.

| Filter (cumulative) | Entries |
|---|---|
| All of EMPIAR | 3,311 |
| Has picked particles | 296 |
| Linked EMDB map with a resolution | 283 |
| `.star` or `.cs` path declared | 122 |
| At least 20,000 particles | 73 |
| Collection order recoverable | 60 |

The 60 are in `data/empiar_candidates.csv`. The `arm` column says whether the deposit keeps
the full picked set (`realistic`, 12 entries) or only the final refined set (`clean`, 45).
Three are unassigned.

## Layout

```
scripts/     01 to 04: pull EMPIAR and EMDB metadata, apply the filters
tools/       build_manifest.py, plus patched copies in variants/
overrides/   per-entry path and sort-key fixes
manifests/   one JSON per entry: the first 20,000 particles in collection order
data/        candidate tables
```

## Running it

Python 3.9+, standard library only.

```
python3 scripts/01_list_empiar.py
python3 scripts/02_fetch_entries.py
python3 scripts/03_fetch_emdb_resolution.py
python3 scripts/04_filter_candidates.py
```

The first three make about 4,000 requests to EBI. EMPIAR grows, so the counts will drift.

```
python3 tools/build_manifest.py EMPIAR-10336 --override overrides/EMPIAR-10336.json
```

This downloads the entry's particle metadata file into `stars/`, sorts particles by the
timestamp or running index in the micrograph name, and writes `manifests/EMPIAR-10336.json`.
A manifest gives each particle as a stack and slice index along with the stack's MRC header
fields, which is enough to fetch single particles by HTTP range request. The tool reads MRC
headers only. It never downloads particle images.

## Known gaps

- 51 of 60 manifests exist. Four of those are partial or have stack paths that did not resolve.
- Order verdicts and arm labels came from reading the first few MB of each particle file.
  Nobody has checked them entry by entry.
- `entries60.json` and the CSV were put together by hand from `candidates73.json` and
  `order_results.json`. No script rebuilds them.
- Some manifests were built with a patched tool from `tools/variants/` (retry behavior, a
  few extra override keys). Which copy built which manifest was not recorded.
- Some overrides are guesses. Each one says so in its `comment` field.
- Where an entry links several EMDB maps, the table uses the best resolution, which may not
  be the map those particles produced.
- Deposited datasets are mostly the ones that worked, and a deposited resolution depends on
  how hard the authors pushed the processing. This set can show whether early data carries
  signal. It says little about sessions that fail.

## Sources

Metadata from [EMPIAR](https://www.ebi.ac.uk/empiar/) and [EMDB](https://www.ebi.ac.uk/emdb/).
No particle images are stored here.
