"""LoRA SFT of LFM2 on micrograph particle yield. Loss only on the answer token(s).

--task band   four ordinal yield classes (default)
--task binary keep / reject, the original setup
--n 0 uses every training row.
"""
import argparse, time, torch, pandas as pd, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from fmt import messages, session_medians

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/LFM2-350M"); ap.add_argument("--out", default="adapters/lfm350")
ap.add_argument("--n", type=int, default=0); ap.add_argument("--task", default="band"); ap.add_argument("--features", default="all"); ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--micro", type=int, default=1)
a = ap.parse_args()
torch.manual_seed(0); torch.set_num_threads(2)

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"])
model = get_peft_model(model, cfg); model.print_trainable_parameters()
model.gradient_checkpointing_enable(); model.enable_input_require_grads()

d = pd.read_csv("data/e10943_all.csv"); med = session_medians(d)
print("task:", a.task)
tr = d[d.split == "train"].sample(frac=1, random_state=0)
if a.n: tr = tr.head(a.n)

def encode(r):
    full = tok.apply_chat_template(messages(r, med, True, a.task, a.features), tokenize=False)
    prompt = tok.apply_chat_template(messages(r, med, False, a.task, a.features), tokenize=False, add_generation_prompt=True)
    ids = tok(full, add_special_tokens=False).input_ids
    p = len(tok(prompt, add_special_tokens=False).input_ids)
    labels = [-100] * p + ids[p:]
    return ids, labels

ex = [encode(r) for _, r in tr.iterrows()]
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
steps = int(np.ceil(len(ex) * a.epochs / a.bs)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
model.train(); t0 = time.time(); order = np.random.default_rng(0)
idx = np.concatenate([order.permutation(len(ex)) for _ in range(int(np.ceil(a.epochs)))])
for s in range(steps):
    b = [ex[i] for i in idx[s * a.bs:(s + 1) * a.bs]]; L = max(len(x[0]) for x in b)
    ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in b])
    lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in b])
    att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in b])
    tot = 0.0
    for j in range(0, len(b), a.micro):
        sl = slice(j, j + a.micro)
        out = model.base_model.model.model(input_ids=ids[sl], attention_mask=att[sl]).last_hidden_state
        m = lab[sl][:, 1:] != -100
        h = out[:, :-1][m]; y = lab[sl][:, 1:][m]
        l = torch.nn.functional.cross_entropy(model.base_model.model.lm_head(h), y) * (a.micro / len(b))
        l.backward(); tot += l.item()
    loss = torch.tensor(tot); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
    if s % 10 == 0: print(f"step {s}/{steps} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
model.save_pretrained(a.out); print("saved", a.out)
