"""Diagnostic: does item index (movieId order in the given data) carry time/session signal?
1) consecutive |d idx| within user vs random pairs  2) NDCG of index-proximity scorers on A-like windows vs pop."""
import os
from ev8 import *
AW = ["A", "A2", "A3", "A4", "A5", "A6"]
D = load_all(AW)
rng = np.random.default_rng(0)
s = tr.sort_values(["userId", "time_idx"])
d = s.groupby("userId").movieId.diff().abs().dropna().to_numpy()
rp = []
for u, g in s.groupby("userId"):
    m = g.movieId.to_numpy()
    if len(m) > 2: a = rng.choice(m, 50); b2 = rng.choice(m, 50); rp.append(np.abs(a - b2))
rp = np.concatenate(rp)
print(f"consecutive |d idx| median {np.median(d):.0f} p25 {np.percentile(d,25):.0f} | random same-user pairs median {np.median(rp):.0f} p25 {np.percentile(rp,25):.0f}", flush=True)
# position of an item's idx vs its first appearance order in train (catalog time proxy)
print("corr(item idx, mean relpos of item)", flush=True)
rel = (tr.time_idx / tr.groupby("userId").time_idx.transform("max").clip(lower=1))
ip = pd.DataFrame({"i": tr.movieId, "r": rel}).groupby("i").r.mean()
print(f"  spearman {pd.Series(ip.index).corr(pd.Series(ip.values), method='spearman'):.3f}", flush=True)
idx = torch.arange(ni, device=DEV, dtype=torch.float32)[None]
for w in AW:
    fit = D[w].fit.sort_values(["userId", "time_idx"])
    res = []
    pop = torch.tensor(np.bincount(fit.movieId, minlength=ni).astype(np.float32), device=DEV)[None].expand(len(U), -1)
    res.append(("pop", torch.nanmean(D[w].nd(pop)).item()))
    for k in (1, 5, 20):
        last = fit.groupby("userId").tail(k).groupby("userId").movieId.apply(np.array).reindex(U)
        L = torch.full((len(U), k), float("nan"), device=DEV)
        for r, a in enumerate(last): L[r, :len(a)] = torch.tensor(a, dtype=torch.float32, device=DEV)
        dist = (idx[:, :, None] - L[:, None, :]).abs().nan_to_num(1e9).amin(2)
        res.append((f"near last{k}", torch.nanmean(D[w].nd(-dist)).item()))
        res.append((f"near last{k} x pop", torch.nanmean(D[w].nd(torch.log1p(pop) - torch.log1p(dist))).item()))
    # targets: |idx - last item idx| vs other unseen liked-by-others items
    print(w, " ".join(f"{a}:{b:.4f}" for a, b in res), flush=True)
