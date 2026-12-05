import numpy as np, pandas as pd, scipy.sparse as sp
from rs.common import load, Bench, topk, per_user_ndcg
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r
def rk(x):
    o = np.full(len(x), np.nan); ok = ~np.isnan(x); o[ok] = (np.argsort(np.argsort(x[ok])) + .5) / ok.sum(); return o
def era(fit, qi=0.1, qu=0.9, iters=30, seed=0):
    u, i = fit.userId.to_numpy(), fit.movieId.to_numpy()
    X = sp.csr_matrix((np.ones(len(u)), (u, i)), shape=(nu, ni))
    U, s, Vt = sp.linalg.svds(X.asfptype(), k=8)
    best = None
    for c in range(8):
        e = rk(U[:, c].astype(float))
        for _ in range(iters):
            d = pd.DataFrame({"u": u, "i": i, "e": e[u]})
            bi = np.full(ni, np.nan); g = d.groupby("i").e.quantile(qi); bi[g.index] = g.values; bi = rk(bi)
            d["b"] = bi[i]; g = d.groupby("u").b.quantile(qu); e = np.full(nu, np.nan); e[g.index] = g.values; e = rk(e)
        viol = np.mean(bi[i] > e[u] + 0.05)
        sprd = np.nanstd(bi)
        if best is None or viol < best[0]: best = (viol, e, bi, c)
        print("  init comp", c, "violation rate", round(viol, 4), flush=True)
    return best
M = [("sl_lw.5", 1), ("sas_rin_t4", 1), ("vae_vae", .5), ("m_gcn_ssm256_ep600", .5), ("m_ease_liked_l100", .5), ("fae3", 1), ("m_sknn_d", .5)]
for w, (fit, v) in b.windows.items():
    excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    viol, e, bi, c = era(fit)
    np.save(f"cache/era_{w}.npy", e); np.save(f"cache/birth_{w}.npy", bi)
    s = sum(wt / (60 + ranks(np.load(f"cache/{n}_{w}.npy"), excl)) for n, wt in M)
    rec = topk(s, excl)
    gap = bi[rec] - e[b.users][:, None]; hit = np.array([[i in t for i in r] for r, t in zip(rec, T)])
    bins = [-2, -.6, -.4, -.2, -.1, -.05, 0, .05, .1, .2, 2]
    print(w, "chosen comp", c, "viol", round(viol, 4))
    print("  rec share by gap(b_i - e_u):", (np.histogram(gap, bins)[0] / gap.size).round(3))
    print("  precision by gap bin      :", [round(float(hit[(gap >= lo) & (gap < hi)].mean()), 3) if ((gap >= lo) & (gap < hi)).any() else None for lo, hi in zip(bins[:-1], bins[1:])])
    tg = np.concatenate([bi[list(t)] - e[u] for u, t in zip(b.users, T) if t]); tg = tg[~np.isnan(tg)]
    print("  target share by gap bin   :", (np.histogram(tg, bins)[0] / len(tg)).round(3))
    hg = np.concatenate([bi[fit.movieId[fit.userId == u].to_numpy()[-10:]] - e[u] for u in b.users[:200]])
    print("  user's last-10 history gap:", (np.histogram(hg, bins)[0] / len(hg)).round(3))
