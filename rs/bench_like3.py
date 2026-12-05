import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r
M = [("sl_lw.5", 1), ("sas_rin_t4", 1), ("vae_vae", .5), ("m_gcn_ssm256_ep600", .5), ("m_ease_neg", .5), ("fae3", 1), ("m_sknn_d", .5)]
res = {}
for w, (fit, v) in b.windows.items():
    excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    base = sum(wt / (60 + ranks(np.load(f"cache/{n}_{w}.npy"), excl)) for n, wt in M)
    res[w, "base"] = per_user_ndcg(topk(base, excl), T); lb = np.log(base)
    pop = np.bincount(fit.movieId, minlength=ni)
    for name in ("bias", "mf8_r.05", "mf32_r.2", "mf64_r.5"):
        z = np.load(f"cache/like_{name}_{w}.npy").astype(np.float64)
        for beta in (0.01, 0.02, 0.04, 0.07):
            res[w, f"{name} beta={beta}"] = per_user_ndcg(topk(lb + beta * z, excl), T)
        zr = 1 / (60 + ranks(z, excl))
        for wt in (0.1, 0.25):
            res[w, f"{name} as RRF member w={wt}"] = per_user_ndcg(topk(base + wt * zr, excl), T)
        zc = np.where(pop[None, :] >= 10, z, z.min())
        for beta in (0.02, 0.04):
            res[w, f"{name} pop>=10 only beta={beta}"] = per_user_ndcg(topk(lb + beta * (zc - z.mean()), excl), T)
for n in dict.fromkeys(k[1] for k in res):
    dB, dA = Bench.paired(res["B", n], res["B", "base"]), Bench.paired(res["A", n], res["A", "base"])
    print(f"{n:32s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})", flush=True)
