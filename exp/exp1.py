import sys, torch, numpy as np
sys.path.insert(0, "/home/youngjoon/recommendation/exp")
from ev8 import *
D = load_all()
ref = per_user(D, lambda d: d.nd(d.rrf()))
print("W0     ", summ(D, lambda d: d.nd(d.rrf()))[1], flush=True)
print("8-mean ", np.mean([torch.nanmean(ref[w]).item() for w in WIN]))
for m in MODELS:
    print(" alone", m, summ(D, lambda d: d.nd(-d.rank(AB[m])))[1], flush=True)
# 1) per-member k search, optimise on C (6 windows), report A/B
def cmean(f, ws=CW): return float(np.mean([torch.nanmean(f(D[w])).item() for w in ws]))
ks = {m: 60.0 for m in MODELS}; best = cmean(lambda d: d.nd(d.rrf(ks=ks)))
for rnd in range(2):
    for m in MODELS:
        for k in (10, 20, 40, 60, 100, 200, 400):
            t = dict(ks); t[m] = float(k); o = cmean(lambda d: d.nd(d.rrf(ks=t)))
            if o > best + 1e-5: best, ks = o, t
    print("k-search rnd", rnd, ks, "C", round(best, 4), "|", summ(D, lambda d: d.nd(d.rrf(ks=ks)), ref)[1], flush=True)
# 2) popularity as extra RRF member (liked count in fit), weight g
for kind in ("all", "liked", "late"):
    for g in (0.1, 0.25, 0.5):
        def f(d, kind=kind, g=g):
            fit = d.fit
            if kind == "liked": fit = fit[fit.rating >= 4]
            if kind == "late":
                n = fit.groupby("userId").time_idx.transform("max") + 1; fit = fit[fit.time_idx >= 0.7 * n]
            pop = torch.zeros(ni, device=DEV); pop.index_add_(0, torch.as_tensor(fit.movieId.to_numpy(), device=DEV), torch.ones(len(fit), device=DEV))
            pr = to_rank(pop[None].expand(len(U), ni).clone(), d.excl)
            return d.nd(d.rrf() + g / (60 + pr))
        print(f"pop {kind} g{g}", summ(D, f, ref)[1], flush=True)
