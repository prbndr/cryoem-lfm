# Cryo-EM micrograph triage with LFM2-350M

## Question
Can a small model, post-trained on a facility's own outcomes, decide which micrographs to keep from per-micrograph CTF and motion stats?

## Data (EMPIAR-10943)
- 4,000 micrographs with the full RELION project deposited.
- Features: CTF max resolution, figure of merit, astigmatism, defocus, total/early/late motion, plus session medians in the prompt.
- **Label is an outcome:** did the micrograph contribute at least one particle to the final deposited refinement (Refine3D/job104)? Traced the job lineage from the final map back to extraction. 58.6% keep.
- Split by **grid square** (15 squares): 2,628 train, 1,372 held out, so the model can't learn from neighboring holes.

## Results on 1,372 held-out micrographs

| Method | AUC | Balanced acc. |
|---|---|---|
| Facility rule of thumb (CTF ≤ 4 Å, motion ≤ 20 Å) | n/a | 0.483 |
| Published pipeline default (CTF ≤ 6 Å, motion ≤ 45 Å) | n/a | 0.578 |
| LFM2-350M zero-shot | 0.48 | 0.50 (says keep for everything) |
| **LFM2-350M + LoRA SFT** (1,600 examples, 1 epoch, CPU) | **0.57** | **0.56** |
| Gradient-boosted trees, same 1,600 examples | 0.67 | 0.61 |

Per-grid-square AUC for the fine-tuned model ranged from 0.52 to 0.73.

## What it means
1. **CTF fit quality is non-monotonic against usefulness.** Micrographs that produced particles had *worse* CTF fits (median 3.71 Å vs 3.40 Å); scoring by fit resolution gives AUC 0.445, below chance. Thin or empty ice fits cleanly and has no protein. Tightening the cutoff from 6 Å to 4 Å drops balanced accuracy from 0.578 to 0.484. See `baselines.py`.
2. **Post-training works:** the model went from chance to a real signal using one CPU-hour of LoRA.
3. **It doesn't justify an LLM for this input.** On eight numbers, a tree model wins at a fraction of the cost. A language model earns its place when the input is richer: the micrograph or power spectrum itself (LFM2-VL), session logs, operator notes, or when the output is an action plus an explanation.
4. **The ceiling is in the features.** Both models top out because summary stats miss what an expert sees in the image. Next step: thumbnails and power spectra into LFM2-VL, with the same outcome labels and the same grid-square split.

## Setup notes
- LFM2-350M, LoRA r=16 on attention, conv in/out projections and FFN (6M trainable params). Loss only on the answer tokens. lr 2e-4, batch 8, gradient checkpointing, fp32 on 2 CPU cores (~55 min).
- Scoring uses next-token log-prob of "keep" minus "reject".
- Caveats: one dataset, one sample type (helical filaments), one seed, 1,600 of 2,628 training examples. "Contributed to the final map" mixes micrograph quality with picking and classification choices.

## Files
`prep.py` (labels and split), `fmt.py` (prompt), `train.py` (LoRA SFT), `score.py` (eval), `merge.py` (EMPIAR star-file join).
