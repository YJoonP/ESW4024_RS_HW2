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
    r_sa = rk(f"cache/sas_rin_t4_{w}.npy")
    r_sl = 1 / (np.load(f"cache/rrf_base_{w}.npy").astype(np.float64) - 1 / (60 + r_sa)) - 60
    r_t = [rk(f"cache/{n}_{w}.npy") for n in ("vae_vae", "m_gcn_ssm256_ep600", "m_ease_liked_l100")]
    def mix(wsl, wsa, wt, k=60):
        return wsl / (k + r_sl) + wsa / (k + r_sa) + sum(wt / (k + r) for r in r_t)
    C = {"submitted (1,1,.5) k=60": mix(1, 1, .5), "sl1.5 sa1 t.5": mix(1.5, 1, .5), "sl1 sa1.5 t.5": mix(1, 1.5, .5),
         "sl1 sa.5 t.5": mix(1, .5, .5), "sl.5 sa1 t.5": mix(.5, 1, .5), "sl1 sa1 t.35": mix(1, 1, .35), "sl1 sa1 t.7": mix(1, 1, .7),
         "k=20": mix(1, 1, .5, 20), "k=120": mix(1, 1, .5, 120), "k=10": mix(1, 1, .5, 10), "k=300": mix(1, 1, .5, 300)}
    for n, s in C.items():
        res[w, n] = per_user_ndcg(topk(s, excl), T)
ref = "submitted (1,1,.5) k=60"
for n in dict.fromkeys(k[1] for k in res):
    dB, dA = Bench.paired(res["B", n], res["B", ref]), Bench.paired(res["A", n], res["A", ref])
    print(f"{n:26s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})")
