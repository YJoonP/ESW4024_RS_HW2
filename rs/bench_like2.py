import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
def roc_auc_score(y, s):
    y = np.asarray(y, bool); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
from rs.common import load, Bench, topk, per_user_ndcg
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r
M = [("sl_lw.5", 1), ("sas_rin_t4", 1), ("vae_vae", .5), ("m_gcn_ssm256_ep600", .5), ("m_ease_neg", .5), ("fae3", 1), ("m_sknn_d", .5)]
def lmf(fit, dev, dim, reg, epochs=300, seeds=3):
    u = torch.as_tensor(fit.userId.to_numpy(), device=dev); i = torch.as_tensor(fit.movieId.to_numpy(), device=dev)
    y = torch.as_tensor((fit.rating.to_numpy() >= 4).astype(np.float32), device=dev); out = 0
    for s in range(seeds):
        torch.manual_seed(s)
        P = (torch.randn(nu, dim, device=dev) * .05).requires_grad_(); Q = (torch.randn(ni, dim, device=dev) * .05).requires_grad_()
        bu = torch.zeros(nu, device=dev, requires_grad=True); bi = torch.zeros(ni, device=dev, requires_grad=True); mu = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.Adam([P, Q, bu, bi, mu], lr=0.01)
        for _ in range(epochs):
            z = mu + bu[u] + bi[i] + ((P[u] * Q[i]).sum(1) if dim else 0)
            loss = F.binary_cross_entropy_with_logits(z, y) + reg * ((P[u] ** 2).sum(1).mean() + (Q[i] ** 2).sum(1).mean()) + reg * 0.3 * ((bu[u] ** 2).mean() + (bi[i] ** 2).mean())
            opt.zero_grad(); loss.backward(); opt.step()
        U = torch.as_tensor(b.users, device=dev)
        out = out + (mu + bu[U][:, None] + bi[None, :] + (P[U] @ Q.T if dim else 0)).detach().cpu().numpy() / seeds
    return out
res = {}
for w, (fit, v) in b.windows.items():
    dev = "cuda:0" if w == "A" else "cuda:1"; excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    base = sum(wt / (60 + ranks(np.load(f"cache/{n}_{w}.npy"), excl)) for n, wt in M)
    res[w, "base"] = per_user_ndcg(topk(base, excl), T)
    row = {u: k for k, u in enumerate(b.users)}; vv = v[v.userId.isin(row)]
    ur, ir, yr = vv.userId.map(row).to_numpy(), vv.movieId.to_numpy(), (vv.rating >= 4).to_numpy()
    lb = np.log(base)
    print(w, "AUC(liked | rated in window): ensemble score", round(roc_auc_score(yr, lb[ur, ir]), 4), end=" | ")
    for name, dim, reg in (("bias", 0, 0.02), ("mf8 r.05", 8, 0.05), ("mf32 r.05", 32, 0.05), ("mf32 r.2", 32, 0.2), ("mf64 r.5", 64, 0.5)):
        z = lmf(fit, dev, dim, reg); np.save(f"cache/like_{name.replace(' ', '_')}_{w}.npy", z.astype(np.float32))
        print(name, round(roc_auc_score(yr, z[ur, ir]), 4), end=" | ", flush=True)
        for beta in (0.1, 0.2, 0.4):
            res[w, f"{name} beta={beta}"] = per_user_ndcg(topk(lb + beta * z, excl), T)
    print()
for n in dict.fromkeys(k[1] for k in res):
    dB, dA = Bench.paired(res["B", n], res["B", "base"]), Bench.paired(res["A", n], res["A", "base"])
    print(f"{n:22s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})", flush=True)
