import numpy as np, pandas as pd
from rs.common import load, Bench, topk, per_user_ndcg
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


w = "A"; fit, v = b.windows[w]; excl = b.excl[w]
g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
S = np.load(f"cache/rrf_base_{w}.npy").astype(np.float64) + sum(0.5 / (60 + ranks(np.load(f"cache/{n}_{w}.npy"), excl)) for n in ("vae_vae", "m_gcn_ssm256_ep600", "m_ease_liked_l100"))
R = topk(S, excl, k=500)
nd = per_user_ndcg(R[:, :20], T)
pop = np.bincount(fit.movieId, minlength=ni)
nh = fit.groupby("userId").size().reindex(b.users).to_numpy(); nt = np.array([len(t) for t in T])
df = pd.DataFrame(dict(nd=nd, nh=nh, nt=nt))
print("overall", np.nanmean(nd).round(4), "| users with zero hits in top-20:", (nd == 0).mean().round(3), "| users w/o liked target:", (nt == 0).mean().round(3))
print(df[df.nt > 0].groupby(pd.cut(df.nh, [0, 20, 40, 80, 160, 320, 5000])).agg(users=("nd", "size"), ndcg=("nd", "mean"), zero=("nd", lambda x: (x == 0).mean()), targets=("nt", "median")).round(3))
tp = np.concatenate([pop[list(t)] for t in T if t])
print("liked targets by train popularity: cold(0)", (tp == 0).mean().round(3), "| 1-2:", ((tp > 0) & (tp <= 2)).mean().round(3), "| 3-9:", ((tp >= 3) & (tp < 10)).mean().round(3), "| 10-49:", ((tp >= 10) & (tp < 50)).mean().round(3), "| 50+:", (tp >= 50).mean().round(3))
# recall of liked targets by popularity bucket at top-20/100/500
for lo, hi in [(0, 0), (1, 2), (3, 9), (10, 49), (50, 10**6)]:
    out = []
    for k in (20, 100, 500):
        hit = tot = 0
        for r, t in zip(R, T):
            tt = {i for i in t if lo <= pop[i] <= hi}; tot += len(tt); hit += len(tt & set(r[:k]))
        out.append(hit / max(tot, 1))
    print(f"  pop {lo}-{hi}: recall@20 {out[0]:.3f} @100 {out[1]:.3f} @500 {out[2]:.3f}")
# oracle rerank of top-100 / top-500 candidates
disc = 1 / np.log2(np.arange(2, 22))
for k in (50, 100, 500):
    o = [disc[:min(len(t & set(r[:k])), 20)].sum() / disc[:min(len(t), 20)].sum() for r, t in zip(R, T) if t]
    print(f"oracle rerank within top-{k}: NDCG {np.mean(o):.3f}")
