# cryoem-lfm

Two experiments on the same question: **cryo-EM decisions are made against proxies nobody has checked against outcomes.**

A facility throws away micrographs on a CTF threshold. A session keeps running because the particle count looks healthy. Both are proxies for "will this produce a structure," and in neither case has anyone gone back and measured whether the proxy predicts the outcome.

| | [`triage/`](triage/) | [`early-stop/`](early-stop/) |
|---|---|---|
| decision | which micrographs to keep | when to stop collecting |
| unit | one micrograph | one session |
| label | did it contribute particles to the final deposited map | the deposited EMDB resolution |
| coverage | 1 dataset | 60 candidates |
| state | result in hand | prep done, test not run |

## triage/

Two tracks on the same label.

**Scalars.** Post-trains LFM2-350M to score micrographs from their CTF and motion statistics, labeled by whether the micrograph actually contributed particles to the final deposited refinement. The label comes from tracing the RELION job lineage backwards from the deposited map.

The finding is that **CTF fit quality relates to downstream usefulness non-monotonically.** Micrographs that produced particles had *worse* fits than those that didn't, 3.71 A median against 3.40 A. Scoring by fit resolution with the conventional lower-is-better assumption gives AUC 0.445, below chance. A loose cutoff still helps, because a fit worse than about 6 A does mean an unusable image. Tightening it destroys accuracy:

| CTF cutoff | passes | balanced acc. |
|---|---|---|
| <= 6 A | 84.1% | 0.578 |
| <= 5 A | 78.8% | 0.566 |
| <= 4 A | 64.9% | 0.484 |
| <= 3 A | 7.7% | 0.473 |

A facility tightening its CTF threshold to improve data quality is, on this dataset, making selection worse. Total motion carries nothing at all: a 45 A cutoff passes 100% of micrographs.

LoRA fine-tuning moved the model from chance to AUC 0.57 in about an hour on two CPU cores. Gradient-boosted trees on the same eight features reach 0.67, and the published CTF <= 6 A threshold beats the fine-tuned model on balanced accuracy. Eight summary statistics do not contain much signal, and most of what is there sits in one variable.

**The power spectrum.** That conclusion pointed at the picture, so the second track gives the model the image CtfFind already produces. On 884 micrographs, 436 train and 298 held out:

| method | AUC | balanced acc. |
|---|---|---|
| `rlnCtfMaxResolution`, the incumbent | 0.455 | n/a |
| d1-2B zero-shot | 0.462 | 0.502 |
| d1-omni-600M zero-shot, question rewritten | 0.572 | 0.550 |
| trees on 9 scalars, same split | 0.604 | 0.551 |
| linear probe on d1-omni-600M's frozen image features | **0.752** | **0.689** |

Two things worth pulling out. A smaller model with a better-posed question beat the larger one by 0.11, so part of the apparent capability gap was the prompt. And freezing the same encoder and fitting logistic regression on its image embeddings gets 0.752, which says the information was in the representation and the model could not reach it through a natural-language question it has no prior for. The picture also beats the scalars CtfFind computes from it, 0.752 against 0.604 on identical rows.

Details, architecture and caveats in [`triage/README.md`](triage/README.md).

## early-stop/

Asks whether the first few thousand particles of a session predict how the session ends. Filters all of EMPIAR down to 60 entries that deposit particles, link to an EMDB resolution, hold at least 20,000 particles, and have recoverable collection order.

The plan is to run 2D classification on the first 2k, 5k, 10k and 20k particles and check whether early class quality tracks final resolution better than particle count does. **That test has not been run.** Steps 1 and 2, dataset selection and order recovery, are done.

The asset is `manifests/`. Each one gives every particle as a stack path plus slice index along with the MRC header fields, which is enough to fetch individual particles over HTTP range requests. 51 of 60 entries have one. The tooling reads headers only and never downloads a particle stack, which is what makes the experiment tractable at all: the candidate entries run from 15 GB to 28 TB.

## Where the two meet

Neither track can answer the other's question alone, for a reason that is itself the interesting finding.

The triage label is micrograph-level, so it needs the depositor to have uploaded their intermediate processing. Scanning all 60 early-stop candidates, **45 have no processing metadata whatsoever** and only one has a full RELION project with CtfFind output. EMPIAR-10943 is close to unique. The early-stop label is session-level and comes from EMDB, so it exists for all 60.

So one framing scales and the other labels rigorously. The experiment that uses both is early-particle scoring against final resolution across the 60, with "quality" defined by downstream survival rather than by a heuristic.

One warning the triage result gives the early-stop test: if early class quality ends up derived from CTF fit, it may reproduce the same inversion. Check the direction before trusting the number.

## Shared limitation

Every deposited dataset is one that worked. Neither track has a failed session, and a deposited resolution partly reflects how hard the authors pushed the processing rather than how good the data was. This can show whether early signal exists. It says little about sessions that fail, which is the case a facility most wants predicted.

The data that would answer that sits on facility drives and is almost never published.

## Credits

`early-stop/` is [Aaron Kanzer](https://github.com/aaronkanzer)'s work, merged from [cryoem-early-stop-sandbox](https://github.com/aaronkanzer/cryoem-early-stop-sandbox) with his original history intact. `triage/` is mine.

Data from [EMPIAR](https://www.ebi.ac.uk/empiar/) and [EMDB](https://www.ebi.ac.uk/emdb/). Base model [LiquidAI/LFM2-350M](https://huggingface.co/LiquidAI/LFM2-350M).
