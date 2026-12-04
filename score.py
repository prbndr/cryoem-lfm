"""Score keep vs reject by next-token log-probs. Usage: score.py MODEL_DIR [ADAPTER_DIR] OUT_CSV [N]"""
import sys, torch, pandas as pd, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
from fmt import messages, session_medians

import argparse
ap = argparse.ArgumentParser(); ap.add_argument("model_dir"); ap.add_argument("out")
ap.add_argument("--adapter"); ap.add_argument("--n", type=int)
a = ap.parse_args(); model_dir, adapter, out, n = a.model_dir, a.adapter, a.out, a.n
torch.set_num_threads(2)

tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
if adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter)
model.eval()

d = pd.read_csv("data/e10943_all.csv")
med = session_medians(d)
ev = d[d.split == "eval"]
if n:
    ev = ev.sample(n, random_state=0)
k_id = tok.encode("keep", add_special_tokens=False)[0]
r_id = tok.encode("reject", add_special_tokens=False)[0]

scores = []
with torch.no_grad():
    for i, (_, r) in enumerate(ev.iterrows()):
        p = tok.apply_chat_template(messages(r, med), tokenize=False, add_generation_prompt=True)
        ids = tok(p, return_tensors="pt", add_special_tokens=False)
        lp = torch.log_softmax(model(**ids).logits[0, -1], -1)
        scores.append((lp[k_id] - lp[r_id]).item())
        if i % 200 == 0:
            print(i, flush=True)
ev = ev.assign(score=scores)
ev[["k", "grid", "keep", "score"]].to_csv(out, index=False)
s = np.array(scores)
thr = np.median(s)  # also report calibrated threshold
print(f"AUC {roc_auc_score(ev.keep, s):.3f}  acc@0 {accuracy_score(ev.keep, s > 0):.3f}  "
      f"bal@0 {balanced_accuracy_score(ev.keep, s > 0):.3f}  frac_keep@0 {(s > 0).mean():.3f}")
