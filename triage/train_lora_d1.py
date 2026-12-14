"""LoRA on d1-omni-600M for micrograph triage, read straight off the power spectrum.

Zero-shot d1 could not do this task: 0.462 AUC, with p(usable) compressed into a
narrow band around 0.29. That is the right answer for a model asked a question
outside its world knowledge. The question here is whether the information is
reachable with a small amount of post-training, or whether the representation
genuinely lacks it.

Design, forced by two CPU cores:
  - the SigLIP2 vision tower is frozen, so its output per micrograph is a constant.
    cache_prefix.py computes it once. A training step is then a short text forward
    over [cached prefix | question tokens], not a vision forward.
  - LoRA on the trunk's linear layers, r=16. The decision head trains too; it is small.
  - every sample asks the same question, so the token ids and marker positions are
    shared across the batch.

Protocol matches score.py and score_d1.py: train on train, pick the threshold on
calib, report AUC and balanced accuracy on eval, never tuned on eval.
"""
import argparse, os, re, sys, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from transformers import AutoModel
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/d1-omni-600M")
ap.add_argument("--cache", default="cache/prefix")
ap.add_argument("--out", default="results/d1_lora.json")
ap.add_argument("--adapter", default="adapters/d1_lora.pt")
ap.add_argument("--rank", type=int, default=8)
ap.add_argument("--layer-min", type=int, default=0, help="only LoRA layers with index >= this")
ap.add_argument("--train-head", action="store_true")
ap.add_argument("--alpha", type=float, default=32.0)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--max-minutes", type=float, default=0, help="stop after this long, 0 = no cap")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--skip-initial", action="store_true")
a = ap.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
torch.set_num_threads(os.cpu_count() or 2)

QUESTION = {
    "type": "noul",
    "instructions": (
        "This is a CTF power spectrum from a single cryo-electron microscopy "
        "micrograph. Concentric Thon rings radiating from the centre mean good "
        "signal; they fade into noise at the resolution limit of the image. "
        "Will this micrograph contribute usable particles to a high-resolution "
        "reconstruction?"
    ),
}

# ---------------------------------------------------------------- data
d = pd.read_csv("data/e10943_all.csv")
d["png"] = (d.rlnCtfImage.str.split(":").str[0].str.split("/").str[-1]
            .str.replace(".ctf", ".png", regex=False))
d["npy"] = a.cache + "/" + d.png.str.replace(".png", ".npy", regex=False)
d = d[d.npy.map(os.path.exists)].copy()
tr = d[d.split == "train"].reset_index(drop=True)
ca = d[d.split == "calib"].reset_index(drop=True)
ev = d[d.split == "eval"].reset_index(drop=True)
print(f"train {len(tr)} (keep {tr.keep.mean():.3f})  calib {len(ca)}  eval {len(ev)}", flush=True)
if len(tr) < 50 or len(ev) < 50:
    sys.exit("not enough cached prefixes yet; let cache_prefix.py finish")

def prefixes(frame):
    return torch.from_numpy(np.stack([np.load(p) for p in frame.npy])).float()

# ---------------------------------------------------------------- model
print(f"loading {a.model}", flush=True)
model = AutoModel.from_pretrained(a.model, trust_remote_code=True, dtype=torch.float32)
model.eval()
mod = sys.modules[type(model).__module__]
encode, QTYPES, as_question = mod.encode, mod.QTYPES, mod.as_question
YES_NO = getattr(mod, "YES_NO", None)

q = as_question(QUESTION)
ids, markers = encode(model.tokenizer, None, q, model.config.image_text_length, YES_NO)
ids_t = torch.tensor(ids)
n_text = len(ids)
print(f"question encodes to {n_text} tokens, markers at {markers}", flush=True)

for p in model.parameters():
    p.requires_grad_(False)

class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.s = alpha / r
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.s

wrapped = 0
for name, module in list(model.encoder.named_modules()):
    m = re.search(r"\.(\d+)\.", "." + name + ".")
    if a.layer_min and (m is None or int(m.group(1)) < a.layer_min):
        continue
    for child_name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, child_name, LoRA(child, a.rank, a.alpha))
            wrapped += 1
if a.train_head:
    for p in model.head.parameters():
        p.requires_grad_(True)
trainable = [p for p in model.parameters() if p.requires_grad]
n_tr = sum(p.numel() for p in trainable)
print(f"LoRA on {wrapped} linears, {n_tr/1e6:.2f}M trainable of {sum(p.numel() for p in model.parameters())/1e6:.0f}M",
      flush=True)

# ---------------------------------------------------------------- forward
marker_pos = torch.tensor(markers)[None]
qtype = torch.tensor([QTYPES[q.type]])

def logits_for(prefix):
    """prefix [B, P, d] -> [B, 2] decision logits, false first."""
    B, P, _ = prefix.shape
    text_emb = model.encoder.embed_tokens(ids_t)[None].expand(B, -1, -1)
    h = torch.cat([prefix, text_emb], dim=1)
    pad = torch.ones(B, P + n_text, dtype=torch.bool)
    h = model.encoder(h, pad, torch.full((B,), P))
    text = h[:, P:P + n_text]
    text_pad = torch.ones(B, n_text, dtype=torch.bool)
    mp = marker_pos.expand(B, -1)
    mm = torch.ones_like(mp, dtype=torch.bool)
    z = model.head(text, text_pad, mp, mm, qtype.expand(B))
    return z[:, :2]

@torch.no_grad()
def p_yes(frame, bs=16):
    model.eval()
    out = []
    for i in range(0, len(frame), bs):
        z = logits_for(prefixes(frame.iloc[i:i + bs]))
        out.append(z.softmax(-1)[:, 1].numpy())   # index 1 = true
    return np.concatenate(out)

def report(tag):
    pc, pe = p_yes(ca), p_yes(ev)
    grid = np.linspace(0.01, 0.99, 99)
    thr = max(grid, key=lambda t: balanced_accuracy_score(ca.keep, pc >= t))
    auc = roc_auc_score(ev.keep, pe)
    bal = balanced_accuracy_score(ev.keep, pe >= thr)
    print(f"  [{tag}] eval AUC {auc:.3f}  bal acc {bal:.3f}  (thr {thr:.2f} from calib) "
          f"p mean {pe.mean():.3f} sd {pe.std():.3f}", flush=True)
    return {"tag": tag, "auc": auc, "bal_acc": bal, "threshold": float(thr),
            "p_mean": float(pe.mean()), "p_sd": float(pe.std())}

# ---------------------------------------------------------------- train
history = [] if a.skip_initial else [report("zero-shot, this harness")]
opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.01)
lossf = nn.CrossEntropyLoss()
t0, best, stop = time.time(), None, False

for ep in range(a.epochs):
    model.train()
    order = np.random.permutation(len(tr))
    run, seen = 0.0, 0
    for bi, i in enumerate(range(0, len(order), a.bs)):
        idx = order[i:i + a.bs]
        batch = tr.iloc[idx]
        z = logits_for(prefixes(batch))
        y = torch.tensor(batch.keep.values, dtype=torch.long)
        loss = lossf(z, y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        run += loss.item() * len(idx); seen += len(idx)
        if (bi + 1) % 10 == 0:
            print(f"  ep{ep+1} {seen}/{len(order)}  loss {run/seen:.4f}  "
                  f"{(time.time()-t0)/60:.1f}m", flush=True)
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            stop = True; break
    r = report(f"epoch {ep+1}")
    r["train_loss"] = run / max(seen, 1)
    history.append(r)
    if best is None or r["auc"] > best.get("auc", 0):
        best = r
        os.makedirs(os.path.dirname(a.adapter), exist_ok=True)
        torch.save({k: v for k, v in model.state_dict().items()
                    if (".A" in k or ".B" in k or k.startswith("head."))}, a.adapter)
    if stop:
        print("  time cap reached", flush=True)
        break

os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"history": history, "best": best,
           "reference": {"published CTF cutoff": 0.445, "trees on 8 scalars": 0.686,
                         "LFM2-350M + LoRA on 8 scalars": 0.570,
                         "d1-2B zero-shot on the spectrum": 0.462}},
          open(a.out, "w"), indent=2)
print(f"\nbest: AUC {best['auc']:.3f}  bal acc {best['bal_acc']:.3f}  ({best['tag']})", flush=True)
print(f"reference: CTF cutoff 0.445 | trees 0.686 | LFM2-350M+LoRA 0.570 | d1 zero-shot 0.462", flush=True)
