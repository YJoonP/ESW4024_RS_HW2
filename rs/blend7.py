import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg
from rs.extra import FutureAE
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


def z(s, excl):
    s = np.where(excl, np.nan, s); return np.nan_to_num((s - np.nanmean(s, 1, keepdims=True)) / np.nanstd(s, 1, keepdims=True), nan=-1e9)


res = {}
for w, (fit, v) in b.windows.items():
    excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    base = np.load(f"cache/rrf_base_{w}.npy").astype(np.float64) + sum(0.5 / (60 + ranks(np.load(f"cache/{n}_{w}.npy"), excl)) for n in ("vae_vae", "m_gcn_ssm256_ep600", "m_ease_liked_l100"))
    fa = sum(z(FutureAE(nu, ni, seed=s, device="cuda:0" if w == "A" else "cuda:1").fit(fit).score(b.users), excl) for s in range(3))
    np.save(f"cache/fae3_{w}.npy", fa)
    r_fa, r_sk = ranks(fa, excl), ranks(np.load(f"cache/m_sknn_d_{w}.npy"), excl)
    res[w, "base5"] = per_user_ndcg(topk(base, excl), T)
    res[w, "fae3 alone"] = per_user_ndcg(topk(fa, excl), T)
    for a in (0, .25, .5, 1):
        for c in (0, .25, .5, 1):
            if a or c:
                res[w, f"+fae {a} +sknn {c}"] = per_user_ndcg(topk(base + a / (60 + r_fa) + c / (60 + r_sk), excl), T)
for n in dict.fromkeys(k[1] for k in res):
    dB, dA = Bench.paired(res["B", n], res["B", "base5"]), Bench.paired(res["A", n], res["A", "base5"])
    print(f"{n:22s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})")
