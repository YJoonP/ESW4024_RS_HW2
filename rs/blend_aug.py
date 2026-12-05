import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


SA = ["rin_t4", "rin_t4_cl.1", "rin_t4_cl.5", "rin_t4_cl.1_t1"]
res = {}
for w, (fit, v) in b.windows.items():
    excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    R = {n: 1 / (60 + ranks(np.load(f"cache/sas_{n}_{w}.npy"), excl)) for n in SA}
    sl = np.load(f"cache/rrf_base_{w}.npy").astype(np.float64) - R["rin_t4"]
    vae = 1 / (60 + ranks(np.load(f"cache/vae_vae_{w}.npy"), excl))
    for n in SA:
        res[w, f"{n} alone"] = per_user_ndcg(topk(R[n], excl), T)
        res[w, f"SLIST + {n}"] = per_user_ndcg(topk(sl + R[n], excl), T)
        res[w, f"SLIST + {n} + VAE(0.5)"] = per_user_ndcg(topk(sl + R[n] + 0.5 * vae, excl), T)
    res[w, "SLIST + rin_t4 + cl.1"] = per_user_ndcg(topk(sl + 0.5 * R["rin_t4"] + 0.5 * R["rin_t4_cl.1"], excl), T)
    res[w, "SLIST + rin_t4 + cl.1 + VAE(0.5)"] = per_user_ndcg(topk(sl + 0.5 * R["rin_t4"] + 0.5 * R["rin_t4_cl.1"] + 0.5 * vae, excl), T)
ref = "SLIST + rin_t4"
for n in dict.fromkeys(k[1] for k in res):
    dB, dA = Bench.paired(res["B", n], res["B", ref]), Bench.paired(res["A", n], res["A", ref])
    print(f"{n:36s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})")
