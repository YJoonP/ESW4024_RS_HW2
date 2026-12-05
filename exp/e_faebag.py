"""FAE super-bag (mean z of good FutureAE variants) alone, and as base fa with re-tuned weight (6 A-like windows, paired vs current base)."""
import os
os.environ.setdefault("STK3", "1")
from ev8 import *
AW = os.environ.get("AWS", "A,A2,A3,A4,A5,A6").split(",")
D = load_all(AW); TASTE = ("va", "gc", "ea")
import json
BAGS = json.loads(os.environ["BAGS"]) if os.environ.get("BAGS") else {"ep150": ["fae_mc1_ep150"]}
res = {}; alone = {}
for w in AW:
    d = D[w]; ok = ~torch.isnan(d.idcg)
    n = torch.tensor(d.fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
    def lenf(m, a):
        f = torch.full_like(n, a)
        if m in TASTE: f = torch.where(n < 20, f * .5, f); f = torch.where(n >= 200, f * 1.5, f)
        return f
    R = {m: d.rank(AB[m]) for m in MODELS}
    b0 = d.nd(sum(lenf(m, W0[m]) / (60 + R[m]) for m in MODELS))
    for bn, mem in BAGS.items():
        s = sum(torch.tensor(np.load(f"cache/{x}_{w}.npy"), device=DEV) for x in mem) / len(mem)
        rn = to_rank(s, d.excl); alone.setdefault(bn, []).append(d.nd(-rn)[ok].mean().item())
        for fw in (1.0, 2.0, 3.0):
            b1 = d.nd(sum(lenf(m, (fw if m == "fa" else W0[m])) / (60 + (rn if m == "fa" else R[m])) for m in MODELS))
            res.setdefault((bn, fw), []).append((b1 - b0)[ok])
    for fw in (1.5, 2.0):
        b1 = d.nd(sum(lenf(m, (fw if m == "fa" else W0[m])) / (60 + R[m]) for m in MODELS)); res.setdefault(("old fae3", fw), []).append((b1 - b0)[ok])
for bn in BAGS: print(f"{bn:8s} alone {np.mean(alone[bn]):.4f}  (" + " ".join(f"{x:.3f}" for x in alone[bn]) + ")", flush=True)
for k, v in res.items():
    dd = torch.cat(v); print(f"fa={k[0]:9s} w={k[1]:.1f}: base RRF paired {dd.mean().item():+.4f}±{dd.std().item()/len(dd)**.5:.4f} (" + " ".join(f"{x.mean().item()*1e3:+.1f}" for x in v) + ")", flush=True)
print("FBDONE", flush=True)
