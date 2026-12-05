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
    rr = lambda f: 1 / (60 + ranks(np.load(f), excl))
    seq = np.load(f"cache/rrf_base_{w}.npy").astype(np.float64)
    vae, gcn, ease = rr(f"cache/vae_vae_{w}.npy"), rr(f"cache/m_gcn_ssm256_ep600_{w}.npy"), rr(f"cache/m_ease_liked_l100_{w}.npy")
    C = {"SLIST+SASRec": seq, "+VAE.5 (submitted)": seq + .5 * vae,
         "+VAE.5+GCN.5": seq + .5 * vae + .5 * gcn, "+VAE.5+EASE.5": seq + .5 * vae + .5 * ease,
         "+VAE.5+GCN.5+EASE.5": seq + .5 * vae + .5 * gcn + .5 * ease,
         "+VAE.33+GCN.33+EASE.33": seq + (vae + gcn + ease) / 3,
         "+VAE.5+GCN.75+EASE.75": seq + .5 * vae + .75 * gcn + .75 * ease,
         "+VAE1+GCN1+EASE1": seq + vae + gcn + ease,
         "+GCN.5+EASE.5": seq + .5 * gcn + .5 * ease, "+GCN.75+EASE.75": seq + .75 * gcn + .75 * ease}
    for n, s in C.items():
        res[w, n] = per_user_ndcg(topk(s, excl), T)
ref = "+VAE.5 (submitted)"
for n in dict.fromkeys(k[1] for k in res):
    dB, dA = Bench.paired(res["B", n], res["B", ref]), Bench.paired(res["A", n], res["A", ref])
    print(f"{n:28s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})")
