"""make_sub with per-user weight rules by train length.
argv: out_name [slot=name+name ...] [rule=lo:hi:slot1,slot2:factor ...]"""
import os, sys, numpy as np, pandas as pd, torch
from rs.common import load, seen_mask
tr, te, nu, ni = load(); U = te.userId.to_numpy(); dev = os.environ.get("DEV", "cuda:1")
excl = torch.tensor(seen_mask(tr, U, ni), device=dev)
W0 = dict(sl=1.0, sa=1.0, va=0.5, gc=0.5, ea=0.5, fa=1.0, sk=0.5)
FULL = dict(sl="sl_lw.5", sa="sas_rin_t4", va="vae", gc="gcn", ea="ease_neg", fa="fae3", sk="sknn")
RULES = []
out = sys.argv[1]
for a in sys.argv[2:]:
    k, v = a.split("=")
    if k == "rule":
        lo, hi, slots, f = v.split(":"); RULES.append((float(lo), float(hi), slots.split(","), float(f)))
    else:
        m, _, w = k.partition(":"); FULL[m] = v
        if w: W0[m] = float(w)
n = torch.tensor(tr.groupby("userId").size().reindex(U).to_numpy(), device=dev, dtype=torch.float32)[:, None]
def z(name):
    s = torch.as_tensor(np.load(f"cache/full_{name}.npy"), device=dev, dtype=torch.float32).masked_fill(excl, float("nan"))
    mu = torch.nanmean(s, 1, keepdim=True); sd = torch.sqrt(torch.nanmean((s - mu) ** 2, 1, keepdim=True))
    return torch.nan_to_num((s - mu) / (sd + 1e-9), nan=-1e9)
def rank(s):
    s = s.masked_fill(excl, -float("inf")); r = torch.empty_like(s)
    r.scatter_(1, s.argsort(1, descending=True), torch.arange(1, ni + 1, device=dev, dtype=torch.float32).expand_as(s)); return r
score = 0
for m, a in W0.items():
    if not a: continue
    wt = torch.full_like(n, a)
    for lo, hi, slots, f in RULES:
        if m in slots: wt = torch.where((n >= lo) & (n < hi), a * f, wt)
    names = FULL[m].split("+")
    score = score + wt / (60 + rank(sum(z(x) for x in names) / len(names)))
recs = score.masked_fill(excl, -float("inf")).topk(20, 1).indices.cpu().numpy()
df = pd.DataFrame({"id": te.id, "recommendations": [" ".join(map(str, r)) for r in recs]})
best = pd.read_csv("outputs/2_submitted/0.17338_ens7_negease.csv")
ov = np.mean([len(set(a.split()) & set(b.split())) for a, b in zip(df.recommendations, best.recommendations)])
same = np.mean([a == b for a, b in zip(df.recommendations, best.recommendations)])
ok = (df.id.values == pd.read_csv("data/sample_submission.csv").id.values).all() and all(len(set(r)) == 20 for r in recs)
for lo, hi, slots, f in RULES:
    print(f"rule n in [{lo},{hi}) {slots} x{f}: test users affected {int(((n >= lo) & (n < hi)).sum())}")
print(out, f"| overlap with 0.17338 best: {ov:.2f}/20, identical rows {same:.3f} | format ok {ok}", flush=True)
if out != "-": df.to_csv(f"outputs/1_to_submit/{out}.csv", index=False); print("wrote", out)
