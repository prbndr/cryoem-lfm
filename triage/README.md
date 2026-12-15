# Micrograph triage

Deciding which micrographs are worth keeping, using a facility's own downstream outcomes as the label instead of a threshold on a fit statistic.

Two tracks, same label, same dataset:

| | input | models | state |
|---|---|---|---|
| **scalars** | 8 CTF and motion statistics per micrograph | LFM2-350M, LoRA, gradient-boosted trees | done |
| **image** | the CTF power spectrum itself | d1-2B, d1-omni-600M, linear probe | preliminary |

The scalar track topped out early and said why: eight summary statistics do not carry much, and most of what they carry is in one variable. The image track exists because that conclusion pointed at the picture.

## The problem

A cryo-EM facility throws away micrographs on a threshold. CTF fit resolution worse than some cutoff, accumulated motion above some number. Those are proxies for "will this image contribute to a structure," and nobody has checked them against the outcome.

The checkable version of the question needs a label that is an outcome rather than another proxy: **did this micrograph contribute at least one particle to the final deposited 3D refinement?** That means tracing the RELION job lineage backwards from the deposited map through extraction to the original micrograph, which requires a depositor who uploaded their whole processing project. Most have not. [EMPIAR-10943](https://www.ebi.ac.uk/empiar/EMPIAR-10943/) has.

58.6% of its micrographs clear that bar.

Splits are by **grid square**, never random, so a model cannot learn a hole from its neighbors.

## Track 1: eight scalars

Post-train LFM2-350M to score a micrograph from its CTF and motion statistics, rendered as text against session medians.

**Results, 1,372 held out, 2,268 training:**

| method | AUC | balanced acc. |
|---|---|---|
| facility rule of thumb, CTF ≤ 4 Å and motion ≤ 20 Å | n/a | 0.483 |
| published pipeline default, CTF ≤ 6 Å and motion ≤ 45 Å | n/a | **0.578** |
| LFM2-350M zero-shot | 0.48 | 0.50 |
| LFM2-350M + LoRA SFT, 1,600 examples, 1 epoch, CPU | 0.57 | 0.56 |
| gradient-boosted trees, same examples | **0.67** | 0.61 |

**CTF fit quality is non-monotonic against downstream usefulness.** Micrographs that produced particles had *worse* fits than those that did not, 3.71 Å median against 3.40 Å. Score by fit resolution assuming lower is better and you get AUC 0.445, below chance, so the conventional ranking is inverted across the normal range. Thin or empty ice fits beautifully and contains no protein.

A loose cutoff still helps, because a fit worse than roughly 6 Å does mean an unusable image. The damage comes from tightening it:

| CTF cutoff | passes | balanced acc. |
|---|---|---|
| ≤ 6 Å | 84.1% | 0.578 |
| ≤ 5 Å | 78.8% | 0.566 |
| ≤ 4 Å | 64.9% | 0.484 |
| ≤ 3 Å | 7.7% | 0.473 |

A facility tightening its CTF threshold to improve data quality is, on this dataset, making selection worse at every step. Total motion carries nothing: a 45 Å cutoff passes 100% of micrographs.

Two secondary findings. The published default beats the fine-tuned model, 0.578 against 0.56, and trees beat both. And post-training is cheap: 6M trainable parameters, 1,600 examples, one epoch, two CPU cores, 55 minutes, chance to real signal. That is a statement about adaptation cost, not about this being the right model for this input.

The ceiling is in the features. Summary statistics miss what a microscopist sees in the picture.

## Track 2: the power spectrum

Same label, same splits, but the model gets the image CtfFind already produces.

### Approach

![Six typical power spectra from EMPIAR-10943](docs_sample/power_spectra_examples.png)

Six typical cases, kept on top and discarded below, picked at each class's median CTF fit rather than from the tails. The kept micrographs have the *worse* fit, 3.75 A median against 3.43 A, which is the non-monotonicity from track 1 shown as pictures. The upper-right quadrant of each panel is CtfFind's own fitted model, so the incumbent's estimate is literally in the image the model is given.

A CTF power spectrum shows concentric Thon rings radiating from the center. How far out they extend before dissolving into noise is what an experienced operator reads in under a second. `rlnCtfMaxResolution` is CtfFind's attempt to compress that into one number, and track 1 showed that number is close to useless on its own. The question is whether the picture carries what the summary drops.

Three things were worth separating, and they need different experiments:

1. Can a general decision model answer the question with no training? (zero-shot)
2. If not, is the information absent from the representation, or present but unreachable through the question? (linear probe)
3. Does fine-tuning add anything over a linear readout? (LoRA, unresolved)

### Architecture

```
EMPIAR .ctf (512x512 float32 MRC, one per micrograph)
  |
  |  ps_to_png.py        percentile clip at 1.0 / 99.5, 8-bit, RGB
  v
512x512 PNG  x884, stratified by grid square: 436 train / 150 calib / 298 eval
  |
  +-- score_d1.py ----> d1 system_one, noul and score questions, zero-shot
  |
  +-- cache_prefix.py -> freeze the SigLIP2 tower, cache the 256 x 1024 prefix
            |            embedding per micrograph (~1s each, computed once)
            |
            +-- probe_prefix.py --> mean-pool, logistic regression
            |
            +-- train_lora_d1.py -> LoRA on the trunk + decision head
```

Caching the vision prefix is what makes anything trainable here. The tower is frozen, so its output per micrograph is a constant. Computing it once turns each training step from a vision forward into a short text forward, which is the difference between tractable and not on two CPU cores.

The threshold is always picked on calib and never on eval.

### Preliminary results

All on the same 298 held-out micrographs, with the same 436 training examples:

| method | AUC | balanced acc. |
|---|---|---|
| `rlnCtfMaxResolution`, the incumbent | 0.455 | n/a |
| d1-2B zero-shot, first wording of the question | 0.462 | 0.502 |
| d1-omni-600M zero-shot, question rewritten to describe Thon rings | 0.572 | 0.550 |
| gradient-boosted trees on 9 scalars, same split | 0.604 | 0.551 |
| **linear probe on d1-omni-600M's frozen image features** | **0.752** | **0.689** |

For context, trees reach 0.686 given five times more training data on the full 1,372-row eval split. The probe is working from 436 examples.

**Three things come out of this.**

**The zero-shot failure was partly a prompt.** d1-2B scored 0.462, chance. Rewriting the question to say what Thon rings are and what their extent means, on a model a third the size, gets 0.572. A good share of what looked like a capability gap was the question.

**The information was in the representation the whole time.** Freeze the same encoder, mean-pool its 256 prefix embeddings, fit logistic regression, and you get 0.752. Nothing about the encoder changed between 0.572 and 0.752, only the readout. So the vision tower does encode Thon ring decay, and the model could not reach it through a natural-language question it has no prior for.

The probe is a measuring instrument, not a method. Using the weakest possible readout is the point: if a linear map recovers the signal, the representation holds it separably.

**The picture beats the fitted statistics.** 0.752 against 0.604 on identical rows with identical training data. CtfFind computes those scalars *from* this image, so the comparison is between the summary and the thing it summarizes, and the summary is throwing away most of it.

One useful negative from the zero-shot run: the `ring_extent` score question collapsed, 295 of 298 answered in the same bucket, and `p(usable)` had standard deviation 0.054 across a 0.16 to 0.45 range with means of 0.291 and 0.297 for keep and discard. The model was not confidently wrong, it was correctly uncertain, which is what a calibrated model should return on a question it cannot answer.

### What is unresolved

LoRA on d1-omni-600M has not run to completion. Rank 16 across all 92 trunk linears is 32M trainable parameters, which with the 593M base in fp32 plus optimizer states does not fit in 8 GB. Rank 8 on the upper layers at batch 4 was also killed. It needs bf16 weights or a smaller slice.

The question it would answer is now narrower than it was: how much fine-tuning adds over a linear readout, rather than whether anything is there.

## Reproducing

Everything runs from this directory.

```bash
pip install -r requirements.txt

# --- track 1, scalars ---
huggingface-cli download LiquidAI/LFM2-350M --local-dir models/LFM2-350M
./scripts/fetch_empiar.sh                          # ~300 MB of RELION metadata
python merge.py e10943 empiar/e10943_extract056.star empiar/e10943_final.star
python prep.py                                     # labels, grid-square split
python train.py --n 1600 --epochs 1                # ~55 min on 2 cores
python score.py models/LFM2-350M --adapter adapters/lfm350 results/ft350.csv
python baselines.py

# --- track 2, power spectra ---
huggingface-cli download LiquidAI/LFM2-d1-omni-600M --local-dir models/d1-omni-600M
./fetch_ps_eval.sh                                 # stratified .ctf fetch, ~1 GB
python ps_to_png.py                                # render to 512x512 PNG
python score_d1.py                                 # zero-shot
python cache_prefix.py                             # cache frozen vision prefixes
python probe_prefix.py                             # linear probe
```

`data/e10943_all.csv` is committed, so track 1 runs without the EMPIAR download.

## Files

| | |
|---|---|
| `merge.py` | joins CTF, motion and particle counts from the RELION star files |
| `prep.py` | outcome label and grid-square split |
| `fmt.py` | prompt construction, statistics against session medians |
| `train.py` | LoRA SFT on LFM2, loss on answer tokens only |
| `score.py` | scores by next-token log-prob of "keep" minus "reject" |
| `baselines.py` | threshold sweep against published pipeline defaults |
| `trees.py` | gradient-boosted reference on the same features |
| `fetch_ps_eval.sh` | stratified power-spectrum fetch, proportional within grid square |
| `ps_to_png.py` | 512x512 float32 MRC to percentile-clipped PNG |
| `score_d1.py` | d1 zero-shot, four questions, threshold from calib |
| `cache_prefix.py` | caches the frozen vision tower's prefix embeddings |
| `probe_prefix.py` | linear probe on those embeddings |
| `train_lora_d1.py` | LoRA on d1's trunk and decision head (does not fit in 8 GB yet) |
| `RESULTS.md` | fuller write-up of track 1 |

## LoRA targeting on a hybrid architecture

LFM2 is not a dense transformer. Most layers are gated short convolutions with `in_proj` and `out_proj` rather than attention projections, so the usual recipe of targeting `q_proj, k_proj, v_proj, o_proj` reaches a minority of the stack. Adapters here target attention projections, convolution projections and the FFN together:

```python
target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]
```

Where adapters belong in a hybrid is an open question and these runs did not isolate it.

## Caveats

One dataset, one sample type (helical filaments), one seed. The track 2 numbers come from 884 micrographs, which is a fifth of track 1, because each power spectrum is a separate 1 MB download.

"Contributed to the final map" bundles micrograph quality together with picking and classification decisions made by whoever processed the data, so the label carries their choices as well as the specimen's.

Every deposited dataset is one that worked. There are no failed sessions here, which is the case a facility most wants predicted.

## Related work

The on-the-fly QC pipelines being deployed filter on thresholds of this kind. Neither of the two main ones validates those thresholds against a downstream outcome.

- [Unattended pipeline for on-the-fly quality assessment](https://journals.iucr.org/d/issues/2026/08/00/bar5004/index.html), Acta Cryst D 2026. Filters on CTF fit ≤ 6 Å, drift ≤ 45 Å, power-spectrum quadrant correlation, plus the Miffi CNN on micrographs and 2D-Assess on class averages. The thresholds are stated as empirically chosen defaults.
- [TranSPHIRE](https://www.nature.com/articles/s41467-020-19513-2), Nat Commun 2020. Uses Cinderella, a CNN trained on 3,559 good and 2,433 bad 2D class averages labeled by hand across 20 datasets, and reports that a project-specific model can be retrained from about 40 labeled classes. No classifier accuracy is reported, only downstream resolutions.

The second is the opening. Per-facility retraining from a few dozen labels is already accepted practice, and the label there is a human judgment of whether a class average looks good. Whether that judgment predicts which particles end up in the final structure has not been measured.

## Data and models

[EMPIAR-10943](https://www.ebi.ac.uk/empiar/EMPIAR-10943/), deposited with the full RELION project. Models: [LFM2-350M](https://huggingface.co/LiquidAI/LFM2-350M), [d1-2B](https://huggingface.co/LiquidAI/LFM2-d1-2B), [d1-omni-600M](https://huggingface.co/LiquidAI/LFM2-d1-omni-600M).
