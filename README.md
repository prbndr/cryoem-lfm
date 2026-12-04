# Cryo-EM micrograph triage with LFM2-350M

Post-training a 350M on-device model to decide which micrographs are worth keeping, using a facility's own downstream outcomes as the label.

The short version: the standard threshold rule scored **worse than chance** on this dataset, LoRA fine-tuning took the model from chance to real signal in about an hour on two CPU cores, and gradient-boosted trees on the same eight features beat the language model. All three of those are the point.

## The label

Most micrograph quality work labels on CTF fit and motion, which is a proxy. Here the label is an outcome: **did this micrograph contribute at least one particle to the final deposited 3D refinement?** That means tracing the RELION job lineage backwards from the deposited map (Refine3D/job104) through extraction to the original micrograph.

58.6% of micrographs in EMPIAR-10943 clear that bar.

Splits are by **grid square**, not random, so the model can't learn a hole from its neighbours. 15 squares, 2,628 train, 1,372 held out.

## Results on 1,372 held-out micrographs

| Method | AUC | Balanced acc. |
|---|---|---|
| Standard rule (CTF < 4 Å, motion < 20 Å) | n/a | 0.48 |
| LFM2-350M zero-shot | 0.48 | 0.50 |
| **LFM2-350M + LoRA SFT** (1,600 examples, 1 epoch, CPU) | **0.57** | **0.56** |
| Gradient-boosted trees, same 1,600 examples | 0.67 | 0.61 |

Per-grid-square AUC for the fine-tuned model ranged from 0.52 to 0.73.

Zero-shot, the model answers "keep" for everything, which is why balanced accuracy sits at exactly 0.50.

## What this says

**The usual rule is backwards here.** Micrographs that produced particles had *worse* CTF fits than those that didn't, 3.85 Å median against 3.33 Å. Thin or empty ice fits beautifully and contains no protein. Any facility applying a fixed CTF cutoff on a sample like this is discarding its best data.

**Post-training works on tiny models and tiny budgets.** 6M trainable parameters, 1,600 examples, one epoch, two CPU cores, roughly 55 minutes, and the model goes from chance to a usable signal.

**It does not justify a language model for this input.** On eight numbers, a tree wins at a fraction of the cost. A language model earns the slot when the input is richer: the micrograph or its power spectrum, session logs, operator notes, or when the output has to be an action plus a reason someone can audit.

**The ceiling is in the features, not the model.** Both approaches top out because summary statistics miss what an experienced microscopist sees in the image itself.

## LoRA targeting on a hybrid architecture

LFM2 is not a dense transformer. Most of its layers are gated short convolutions with `in_proj` and `out_proj` rather than attention projections, so the usual recipe of targeting `q_proj, k_proj, v_proj, o_proj` only reaches a minority of the stack. Adapters here target attention projections, convolution projections and the FFN together:

```python
target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]
```

Where adapters belong in a hybrid is an open question. This run did not isolate it.

## Reproducing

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
| `adapters/lfm350/` | the trained adapter, 24 MB |
| `RESULTS.md` | fuller write-up |

## Caveats

One dataset, one sample type (helical filaments), one seed, 1,600 of 2,628 available training examples. "Contributed to the final map" bundles micrograph quality together with picking and classification decisions made by whoever processed the data, so the label carries their choices as well as the specimen's.

## Data

[EMPIAR-10943](https://www.ebi.ac.uk/empiar/EMPIAR-10943/), deposited with the full RELION project. Base model: [LiquidAI/LFM2-350M](https://huggingface.co/LiquidAI/LFM2-350M).
