import numpy as np, pandas as pd
from rs.common import load, Bench, topk
from rs.models import SLIST
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
fit, val = b.windows["A"]; T = b.targets["A"]; excl = b.excl["A"]
S = SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11).fit(fit).score(b.users)
np.save("cache/slist_A_scores.npy", S)
R = topk(S, excl, k=1000)
disc = 1 / np.log2(np.arange(2, 22)); I = disc.sum()
nt = np.array([len(t) for t in T]); nh = fit.groupby("userId").size().reindex(b.users).to_numpy()
sc = np.array([sum(disc[i] for i, x in enumerate(r[:20]) if x in t) / I for r, t in zip(R, T)])
orc = np.array([disc[:min(n, 20)].sum() / I for n in nt])
warm = set(fit.movieId)
orc_w = np.array([disc[:min(len(t & warm), 20)].sum() / I for t in T])
print(f"ours {sc.mean():.4f} | oracle {orc.mean():.4f} | oracle (warm items only) {orc_w.mean():.4f}")
df = pd.DataFrame(dict(nt=nt, nh=nh, sc=sc, orc=orc))
df["bucket"] = pd.cut(df.nt, [0, 5, 10, 20, 50, 100, 1000])
g = df.groupby("bucket").agg(users=("sc", "size"), ours=("sc", "mean"), oracle=("orc", "mean"), share=("sc", "sum"))
g["share"] = (g.share / df.sc.sum()).round(3); print(g.round(4))
for k in (20, 50, 100, 200, 500, 1000):
    hit = np.array([len(set(r[:k]) & t) for r, t in zip(R, T)])
    print(f"recall@{k}: micro {hit.sum() / nt.sum():.3f} macro {(hit / nt).mean():.3f} | users with >=20 hits in top-{k}: {(hit >= 20).mean():.3f} | mean hits {hit.mean():.1f}")
pop = np.bincount(fit.movieId, minlength=ni)
tp = np.concatenate([pop[list(t)] for t in T]); rp = pop[R[:, :20]].ravel()
print("target item popularity quantiles", np.quantile(tp, [.1, .25, .5, .75, .9]), "| recommended", np.quantile(rp, [.1, .25, .5, .75, .9]))
print("targets with pop==0 (cold):", (tp == 0).mean().round(3), " pop<=2:", (tp <= 2).mean().round(3))
