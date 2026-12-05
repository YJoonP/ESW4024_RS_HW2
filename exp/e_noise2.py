"""Public-subset noise for whole-system differences: per-user NDCG diff SD between our ensemble and different systems on A,
and the spread of a system's mean over random 50% / 30% user subsets."""
from ev8 import *
d = W("A")
ens = d.nd(d.rrf())
SYS = {"FutureAE alone": d.nd(-d.rank(AB["fa"])), "SLIST alone": d.nd(-d.rank(AB["sl"])), "SASRec alone": d.nd(-d.rank(AB["sa"])),
       "seq 4 only (sl,sa,fa,sk)": d.nd(d.rrf(dict(sl=1, sa=1, fa=1, sk=.5))), "taste 3 only": d.nd(d.rrf(dict(va=1, gc=1, ea=1)))}
ok = ~torch.isnan(ens); n = int(ok.sum())
g = torch.Generator(device="cpu").manual_seed(0)
e = ens[ok].cpu()
for frac in (0.5, 0.3):
    k = int(n * frac)
    means = torch.stack([e[torch.randperm(n, generator=g)[:k]].mean() for _ in range(4000)])
    print(f"ensemble mean over random {int(frac*100)}% subsets: sd {means.std().item():.4f}, 5-95% {means.quantile(.05).item():.4f} {means.quantile(.95).item():.4f} (full {e.mean().item():.4f})")
for nm, v in SYS.items():
    dd = (v - ens)[ok].cpu()
    print(f"{nm:26s} full-A diff {dd.mean().item():+.4f} | per-user diff SD {dd.std().item():.4f} | SE of diff on 50% subset {dd.std().item()/np.sqrt(n*.5):.4f}, 30% {dd.std().item()/np.sqrt(n*.3):.4f}")
