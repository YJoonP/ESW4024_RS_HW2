"""Single member on one window: alone NDCG, and replacing / adding to sa in the length-rule ensemble."""
import os
os.environ["STK3"] = "1"
from ev8 import *
w, m = os.environ["BW"], os.environ["BM"]
D = load_all([w]); d = D[w]
TASTE = ("va", "gc", "ea")
N = torch.tensor(d.fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
def lenf(mm, a):
    f = torch.full_like(N, a)
    if mm in TASTE: f = torch.where(N < 20, f * .5, f); f = torch.where(N >= 200, f * 1.5, f)
    return f
r = {mm: d.rank(AB[mm]) for mm in MODELS}; rn = d.rank(m)
base = sum(lenf(mm, W0[mm]) / (60 + r[mm]) for mm in MODELS)
alone = torch.nanmean(d.nd(-rn)).item(); b0 = torch.nanmean(d.nd(base)).item()
add = {a: torch.nanmean(d.nd(base + a / (60 + rn))).item() for a in (0.5, 1.0)}
rep = torch.nanmean(d.nd(base - 1 / (60 + r["sa"]) + 1 / (60 + rn))).item()
print(f"{m} {w}: alone {alone:.4f} | ens {b0:.4f} add.5 {add[0.5]:.4f} add1 {add[1.0]:.4f} replace sa {rep:.4f}", flush=True)
