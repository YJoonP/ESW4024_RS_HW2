import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


res = {}
for w, (fit, v) in b.windows.items():
    excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    rk = lambda f: ranks(np.load(f), excl)
    rest = 1 / (60 + rk(f"cache/sl_lw.5_{w}.npy")) + sum(0.5 / (60 + rk(f"cache/{n}_{w}.npy")) for n in ("vae_vae", "m_gcn_ssm256_ep600", "m_ease_liked_l100"))
    s3, s7 = np.load(f"cache/sas_rin_t4_{w}.npy").astype(np.float64), np.load(f"cache/sas_rin_t4_s3to9_{w}.npy").astype(np.float64)
    s10 = np.where(excl, -1e9, 0.3 * s3 + 0.7 * s7)
    for n, s in (("3 seeds", s3), ("7 other seeds", s7), ("10 seeds", s10)):
        r = ranks(s, excl)
        res[w, n + " alone"] = per_user_ndcg(topk(-r, excl), T); res[w, n + " in ensemble"] = per_user_ndcg(topk(rest + 1 / (60 + r), excl), T)
for n in dict.fromkeys(k[1] for k in res):
    ref = "3 seeds " + n.split(" ", 2)[-1] if "alone" in n else "3 seeds in ensemble"
    ref = "3 seeds alone" if n.endswith("alone") else "3 seeds in ensemble"
    dB, dA = Bench.paired(res["B", n], res["B", ref]), Bench.paired(res["A", n], res["A", ref])
    print(f"{n:28s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})")
