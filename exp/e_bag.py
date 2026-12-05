"""Does bagging more seeds help SASRec on A2? single (stk_), 3 seeds (stk3_), 6 seeds (stk3 + seed_ s3..s5); alone and in the length-rule ensemble."""
import os
os.environ["STK3"] = "1"
from ev8 import *
w = os.environ.get("BW", "A2"); m = os.environ.get("BM", "sa")
D = load_all([w]); d = D[w]
def zl(p): a = np.load(p).astype(np.float64); a[a < -1e8] = np.nan; return a
one = zl(f"cache/stk_{m}_{w}.npy" if m != "ea" else f"cache/stk_en_{w}.npy"); three = zl(f"cache/stk3_{m}_{w}.npy")
extra = [zl(f"cache/seed_{m}_{w}_s{s}.npy") for s in range(3, 10) if os.path.exists(f"cache/seed_{m}_{w}_s{s}.npy")]
six = (3 * three + sum(extra)) / (3 + len(extra))
TASTE = ("va", "gc", "ea")
N = torch.tensor(d.fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
def lenf(mm, a):
    f = torch.full_like(N, a)
    if mm in TASTE: f = torch.where(N < 20, f * .5, f); f = torch.where(N >= 200, f * 1.5, f)
    return f
def ens(sub):
    r = {mm: d.rank(AB[mm]) for mm in MODELS}; r[m] = to_rank(np.nan_to_num(sub, nan=-1e9), d.excl)
    return sum(lenf(mm, W0[mm]) / (60 + r[mm]) for mm in MODELS)
for nm, a in (("1 seed", one), ("3 seeds", three), (f"{3 + len(extra)} seeds", six)):
    alone = torch.nanmean(d.nd(torch.tensor(np.nan_to_num(a, nan=-1e9), device=DEV, dtype=torch.float32))).item()
    e = torch.nanmean(d.nd(ens(a))).item()
    print(f"{m} {w} {nm}: alone {alone:.4f} | ensemble+len {e:.4f}", flush=True)
