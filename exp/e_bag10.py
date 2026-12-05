"""SASRec 3 seeds vs 10 seeds (existing sas_rin_t4 + s3to9) on A and B: alone and in the length-rule ensemble."""
from ev8 import *
D = load_all(["A", "B"])
TASTE = ("va", "gc", "ea")
def zl(p): a = np.load(p).astype(np.float64); a[a < -1e8] = np.nan; return a
for w in ("A", "B"):
    d = D[w]
    three = zl(f"cache/sas_rin_t4_{w}.npy"); seven = zl(f"cache/sas_rin_t4_s3to9_{w}.npy"); ten = (3 * three + 7 * seven) / 10
    N = torch.tensor(d.fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
    def lenf(mm, a):
        f = torch.full_like(N, a)
        if mm in TASTE: f = torch.where(N < 20, f * .5, f); f = torch.where(N >= 200, f * 1.5, f)
        return f
    base = {mm: d.rank(AB[mm]) for mm in MODELS}
    for nm, a in (("3 seeds", three), ("7 seeds s3-9", seven), ("10 seeds", ten)):
        r = dict(base); r["sa"] = to_rank(np.nan_to_num(a, nan=-1e9), d.excl)
        alone = torch.nanmean(d.nd(torch.tensor(np.nan_to_num(a, nan=-1e9), device=DEV, dtype=torch.float32))).item()
        e = d.nd(sum(lenf(mm, W0[mm]) / (60 + r[mm]) for mm in MODELS))
        e15 = d.nd(sum(lenf(mm, W0[mm] * (1.5 if mm == "sa" else 1)) / (60 + r[mm]) for mm in MODELS))
        print(f"{w} sa {nm}: alone {alone:.4f} | ensemble+len {torch.nanmean(e).item():.4f} | sa x1.5 {torch.nanmean(e15).item():.4f}", flush=True)
