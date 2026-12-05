import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r
M = [("sl_lw.5", 1), ("sas_rin_t4", 1), ("vae_vae", .5), ("m_gcn_ssm256_ep600", .5), ("m_ease_liked_l100", .5), ("fae3", 1), ("m_sknn_d", .5)]
res = {}
for w, (fit, v) in b.windows.items():
    excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    s = sum(wt / (60 + ranks(np.load(f"cache/{n}_{w}.npy"), excl)) for n, wt in M)
    pop = np.bincount(fit.movieId, minlength=ni)
    rec = topk(s, excl); res[w, "base7"] = per_user_ndcg(rec, T)
    bins = [0, 1, 3, 10, 50, 1e9]
    tp = np.concatenate([pop[list(t)] for t in T if t])
    print(w, "rec pop share", (np.histogram(pop[rec].ravel(), bins)[0] / rec.size).round(3), "target share", (np.histogram(tp, bins)[0] / len(tp)).round(3),
          "precision by bin", [round(np.mean([i in t for r, t in zip(rec, T) for i in r if lo <= pop[i] < hi] or [0]), 3) for lo, hi in zip(bins[:-1], bins[1:])])
    r = ranks(s, excl)
    for beta in (-.2, -.1, .1, .2, .4):
        res[w, f"beta {beta}"] = per_user_ndcg(topk(-np.log(r) - beta * np.log1p(pop)[None, :], excl), T)
for n in dict.fromkeys(k[1] for k in res):
    dB, dA = Bench.paired(res["B", n], res["B", "base7"]), Bench.paired(res["A", n], res["A", "base7"])
    print(f"{n:12s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})")
