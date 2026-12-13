"""Score the held-out split.

band task  reads first-token log-probs for none/low/medium/high, softmaxes them,
           and ranks by expected band index (0-3). That expected value is a
           continuous score, so it gives an AUC directly comparable to the
           binary run.

The decision threshold is chosen on the calib split (grid squares held out of
training and never scored for reporting), not on eval.
"""
import argparse, torch, numpy as np, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
from fmt import messages, session_medians, BANDS

ap = argparse.ArgumentParser()
ap.add_argument("model_dir"); ap.add_argument("out")
ap.add_argument("--adapter"); ap.add_argument("--n", type=int); ap.add_argument("--task", default="band"); ap.add_argument("--features", default="all")
# float32 is the default so the earlier LFM2-350M numbers stay reproducible.
# Anything at 1B or above needs bfloat16: this box has 7GB, and LFM3-1.7B in
# float32 wants 6.8GB and gets OOM-killed partway through loading weights.
ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
a = ap.parse_args()
torch.set_num_threads(2)

tok = AutoTokenizer.from_pretrained(a.model_dir)
model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=getattr(torch, a.dtype))
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()

d = pd.read_csv("data/e10943_all.csv")
med = session_medians(d)
labels = BANDS if a.task == "band" else ["reject", "keep"]
ids = [tok.encode(w, add_special_tokens=False)[0] for w in labels]
assert len(set(ids)) == len(ids), "label first tokens collide"


def run(split):
    sub = d[d.split == split]
    if a.n:
        sub = sub.sample(min(a.n, len(sub)), random_state=0)
    rows = []
    with torch.no_grad():
        for i, (_, r) in enumerate(sub.iterrows()):
            p = tok.apply_chat_template(messages(r, med, False, a.task, a.features),
                                        tokenize=False, add_generation_prompt=True)
            enc = tok(p, return_tensors="pt", add_special_tokens=False)
            lp = torch.log_softmax(model(**enc).logits[0, -1], -1)[ids]
            prob = torch.softmax(lp, -1).numpy()
            # expected band index: a continuous relevance score
            score = float((prob * np.arange(len(labels))).sum())
            rows.append({"k": r.k, "grid": r.grid, "keep": int(r.keep),
                         "band_idx": int(r.band_idx), "pred": int(prob.argmax()),
                         "score": score})
            if i % 200 == 0:
                print(f"  {split} {i}/{len(sub)}", flush=True)
    return pd.DataFrame(rows)


cal = run("calib")
ev = run("eval")

# threshold for keep/reject chosen on calib only
grid = np.linspace(cal.score.min(), cal.score.max(), 200)
thr = max(grid, key=lambda t: balanced_accuracy_score(cal.keep, cal.score > t))
print(f"\nthreshold from calib: {thr:.3f} "
      f"(calib bal.acc {balanced_accuracy_score(cal.keep, cal.score > thr):.3f})")

ev.to_csv(a.out, index=False)
auc = roc_auc_score(ev.keep, ev.score)
print(f"\nEVAL  n={len(ev)}")
print(f"  AUC (keep vs expected yield)   {auc:.3f}")
print(f"  bal.acc @ calibrated threshold {balanced_accuracy_score(ev.keep, ev.score > thr):.3f}")
print(f"  bal.acc @ midpoint             {balanced_accuracy_score(ev.keep, ev.score > np.median(ev.score)):.3f}")
if a.task == "band":
    print(f"  band accuracy (4-way)          {accuracy_score(ev.band_idx, ev.pred):.3f}")
    print(f"  band within one                {(abs(ev.band_idx - ev.pred) <= 1).mean():.3f}")
    print(f"  Spearman(score, band)          {ev[['score','band_idx']].corr(method='spearman').iloc[0,1]:.3f}")
    print("\n  confusion (rows true, cols pred):")
    print(pd.crosstab(ev.band_idx, ev.pred).reindex(index=range(4), columns=range(4), fill_value=0)
            .rename(index=dict(enumerate(BANDS)), columns=dict(enumerate(BANDS))).to_string())
