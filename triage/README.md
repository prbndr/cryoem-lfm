# Micrograph triage with LFM2-350M

Post-training a 350M on-device model to decide which micrographs are worth keeping, using a facility's own downstream outcomes as the label.

The short version: CTF fit quality relates to downstream usefulness **non-monotonically**, so tightening the usual quality threshold makes selection worse. LoRA fine-tuning took the model from chance to real signal in about an hour on two CPU cores. Gradient-boosted trees on the same eight features beat the language model, and a well-chosen fixed threshold beats it too.

## The label

Most micrograph quality work labels on CTF fit and motion, which is a proxy. Here the label is an outcome: **did this micrograph contribute at least one particle to the final deposited 3D refinement?** That means tracing the RELION job lineage backwards from the deposited map (Refine3D/job104) through extraction to the original micrograph.

58.6% of micrographs in EMPIAR-10943 clear that bar.

Splits are by **grid square**, not random, so the model can't learn a hole from its neighbours. 15 squares, 2,628 train, 1,372 held out.

## Results on 1,372 held-out micrographs

| Method | AUC | Balanced acc. |
|---|---|---|
| Facility rule of thumb (CTF ≤ 4 Å, motion ≤ 20 Å) | n/a | 0.483 |
| Published pipeline default (CTF ≤ 6 Å, motion ≤ 45 Å) | n/a | **0.578** |
| LFM2-350M zero-shot | 0.48 | 0.50 |
| LFM2-350M + LoRA SFT (1,600 examples, 1 epoch, CPU) | 0.57 | 0.56 |
| Gradient-boosted trees, same 1,600 examples | **0.67** | 0.61 |

Per-grid-square AUC for the fine-tuned model ranged from 0.52 to 0.73. Zero-shot, the model answers "keep" for everything, which is why balanced accuracy sits at exactly 0.50.

Run `python baselines.py` for the full threshold sweep.

## What this says

**CTF fit quality is non-monotonic against downstream usefulness, and nobody treats it that way.** Micrographs that produced particles had *worse* CTF fits than those that didn't, 3.71 Å median against 3.40 Å. Taking fit resolution as a score and assuming lower is better gives AUC 0.445, below chance, so the conventional ranking is inverted across the normal range. Thin or empty ice fits beautifully and contains no protein.

Above roughly 6 Å a bad fit does mean an unusable image, which is why a loose cutoff still helps. The damage comes from tightening it:

| CTF cutoff | passes | balanced acc. |
|---|---|---|
| ≤ 6 Å | 84.1% | 0.578 |
| ≤ 5 Å | 78.8% | 0.566 |
| ≤ 4 Å | 64.9% | 0.484 |
| ≤ 3 Å | 7.7% | 0.473 |

A facility tightening its CTF threshold to improve data quality is, on this dataset, monotonically destroying its own selection accuracy. Total motion carries almost nothing: a 45 Å cutoff passes 100% of micrographs and a 20 Å cutoff passes 99.3%.

**The published defaults beat the fine-tuned model.** CTF ≤ 6 Å alone reaches 0.578 balanced accuracy against 0.56 for LoRA SFT, and gradient-boosted trees only reach 0.61. On eight summary statistics there is very little signal for anything to find, and most of it is in one variable.

**Post-training still works, on a tiny budget.** 6M trainable parameters, 1,600 examples, one epoch, two CPU cores, roughly 55 minutes, and the model moves from chance to a real AUC. That is a statement about how cheap adaptation is, not about this being the right model for this input.

**The ceiling is in the features.** Everything here tops out because summary statistics miss what an experienced microscopist sees in the image. The next version has to take the micrograph or its power spectrum, which means a vision model.

## LoRA targeting on a hybrid architecture

LFM2 is not a dense transformer. Most of its layers are gated short convolutions with `in_proj` and `out_proj` rather than attention projections, so the usual recipe of targeting `q_proj, k_proj, v_proj, o_proj` only reaches a minority of the stack. Adapters here target attention projections, convolution projections and the FFN together:

```python
target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]
```

Where adapters belong in a hybrid is an open question. This run did not isolate it.

## Reproducing

Run everything from this directory (`triage/`).

```bash
pip install -r requirements.txt

# base model
huggingface-cli download LiquidAI/LFM2-350M --local-dir models/LFM2-350M

# ~300 MB of RELION metadata from EMPIAR (no micrographs, no particle stacks)
./scripts/fetch_empiar.sh

python merge.py e10943 empiar/e10943_extract056.star empiar/e10943_final.star
python prep.py                                    # labels and grid-square split
python train.py --n 1600 --epochs 1               # LoRA SFT, ~55 min on 2 cores
python score.py models/LFM2-350M --adapter adapters/lfm350 results/ft350.csv
python baselines.py                               # threshold comparison
```

`data/e10943_all.csv` is committed, so training and scoring run without the EMPIAR download. The fetch script is only needed to rebuild the labels from scratch.

## Files

| | |
|---|---|
| `merge.py` | joins CTF, motion and particle counts from the RELION star files |
| `prep.py` | outcome label and grid-square split |
| `fmt.py` | prompt construction, stats against session medians |
| `train.py` | LoRA SFT, loss on answer tokens only |
| `score.py` | eval by next-token log-prob of "keep" minus "reject" |
| `baselines.py` | threshold sweep against published pipeline defaults |
| `adapters/lfm350/` | the trained adapter, 24 MB |
| `RESULTS.md` | fuller write-up |

## Caveats

One dataset, one sample type (helical filaments), one seed, 1,600 of 2,628 available training examples. "Contributed to the final map" bundles micrograph quality together with picking and classification decisions made by whoever processed the data, so the label carries their choices as well as the specimen's.

## Related work

The on-the-fly QC pipelines the field is deploying filter on thresholds of this kind. Neither of the two main ones validates those thresholds against a downstream outcome.

- [Unattended pipeline for on-the-fly quality assessment](https://journals.iucr.org/d/issues/2026/08/00/bar5004/index.html), Acta Cryst D 2026. Filters on CTF fit ≤ 6 Å, drift ≤ 45 Å, power-spectrum quadrant correlation, plus the Miffi CNN on micrographs and 2D-Assess on class averages. The thresholds are stated as empirically chosen defaults.
- [TranSPHIRE](https://www.nature.com/articles/s41467-020-19513-2), Nat Commun 2020. Uses Cinderella, a CNN trained on 3,559 good and 2,433 bad 2D class averages labeled by hand across 20 datasets, and reports that a project-specific model can be retrained from about 40 labeled classes. No classifier accuracy is reported, only downstream resolutions.

The second point is the opening for this line of work. Per-facility retraining from a few dozen labels is already accepted practice, and the label is a human judgment of whether a class average looks good. Whether that judgment predicts which particles end up in the final structure has not been measured.

## Data

[EMPIAR-10943](https://www.ebi.ac.uk/empiar/EMPIAR-10943/), deposited with the full RELION project. Base model: [LiquidAI/LFM2-350M](https://huggingface.co/LiquidAI/LFM2-350M).
