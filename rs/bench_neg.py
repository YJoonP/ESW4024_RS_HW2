import numpy as np, torch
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
    dev = "cuda:0"; excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    u, i, r = fit.userId.to_numpy(), fit.movieId.to_numpy(), fit.rating.to_numpy()
    L = torch.zeros(nu, ni, device=dev, dtype=torch.float64); L[u[r >= 4], i[r >= 4]] = 1
    G = L.T @ L; G += 100 * torch.eye(ni, device=dev, dtype=torch.float64); P = torch.linalg.inv(G); B = P / (-torch.diag(P)); B.fill_diagonal_(0)
    base = sum(wt / (60 + ranks(np.load(f"cache/{n}_{w}.npy"), excl)) for n, wt in M)
    res[w, "base7"] = per_user_ndcg(topk(base, excl), T)
    for neg, thr in ((0, 0), (.25, 2.5), (.5, 2.5), (1, 2.5), (.5, 3), (.5, 2), (1, 1.5)):
        X = torch.zeros(nu, ni, device=dev, dtype=torch.float64); X[u[r >= 4], i[r >= 4]] = 1; X[u[r <= thr], i[r <= thr]] = -neg
        s = (X[b.users] @ B).cpu().numpy()
        res[w, f"ease neg={neg} thr<={thr} alone"] = per_user_ndcg(topk(s, excl), T)
        res[w, f"ease neg={neg} thr<={thr} swap-in"] = per_user_ndcg(topk(base - .5 / (60 + ranks(np.load(f"cache/m_ease_liked_l100_{w}.npy"), excl)) + .5 / (60 + ranks(s, excl)), excl), T)
    del G, P, B; torch.cuda.empty_cache()
for n in dict.fromkeys(k[1] for k in res):
    dB, dA = Bench.paired(res["B", n], res["B", "base7"]), Bench.paired(res["A", n], res["A", "base7"])
    print(f"{n:34s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})")
