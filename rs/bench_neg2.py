import numpy as np, torch, scipy.sparse as sp
from rs.common import load, Bench, topk, per_user_ndcg
from rs.models import SLIST
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r
def ease_neg(fit, dev):
    u, i, r = fit.userId.to_numpy(), fit.movieId.to_numpy(), fit.rating.to_numpy()
    L = torch.zeros(nu, ni, device=dev, dtype=torch.float64); L[u[r >= 4], i[r >= 4]] = 1
    G = L.T @ L; G += 100 * torch.eye(ni, device=dev, dtype=torch.float64); P = torch.linalg.inv(G); B = P / (-torch.diag(P)); B.fill_diagonal_(0)
    L[u[r <= 2.5], i[r <= 2.5]] = -1.0
    return (L[b.users] @ B).cpu().numpy()
def sl_profile(fit, neg, thr, tau=10.0):
    age = (fit.groupby("userId").time_idx.transform("max") - fit.time_idx).to_numpy(); r = fit.rating.to_numpy()
    w = np.exp(-age / tau) * np.where(r >= 4, 1.0, np.where(r <= thr, -neg, 0.5))
    return sp.csr_matrix((w.astype(np.float32), (fit.userId.to_numpy(), fit.movieId.to_numpy())), shape=(nu, ni))
def sknn(fit, neg, thr, dev, k=100, lam_u=0.15, lam_v=20.0, back=0.3, low_w=0.5):
    u, i, t, r = fit.userId.to_numpy(), fit.movieId.to_numpy(), fit.time_idx.to_numpy(), fit.rating.to_numpy()
    n = np.bincount(u, minlength=nu).astype(np.float32); age = n[u] - 1 - t
    W = torch.zeros(nu, ni, device=dev); W[u, i] = torch.as_tensor(np.exp(-age / np.maximum(3.0, lam_u * n[u])), dtype=torch.float32, device=dev)
    S = torch.ones(nu, ni, device=dev); S[u[r <= thr], i[r <= thr]] = -neg
    Bm = (W > 0).float(); U = torch.as_tensor(b.users, device=dev); Wq = W[U]
    sim = (Wq @ Bm.T) / (Wq.sum(1, keepdim=True) * Bm.sum(1)[None, :].sqrt().clamp(min=1)); sim[torch.arange(len(U)), U] = 0
    th = sim.topk(k, 1).values[:, -1:]; sim = torch.where(sim >= th, sim, torch.zeros_like(sim))
    Wq = Wq * S[U]; out = torch.zeros(len(U), ni, device=dev); lw = np.where(r >= 4.0, 1.0, low_w)
    for v, g in fit.groupby("userId").indices.items():
        a = sim[:, v]
        if not (a > 0).any(): continue
        it = torch.as_tensor(i[g], device=dev); p = torch.as_tensor(t[g], dtype=torch.float32, device=dev); d = p[None, :] - p[:, None]
        K = torch.exp(-d.abs() / lam_v) * torch.where(d > 0, 1.0, back); K.fill_diagonal_(0)
        out[:, it] += a[:, None] * ((Wq[:, it] @ K) * torch.as_tensor(lw[g], dtype=torch.float32, device=dev)[None, :])
    return out.cpu().numpy()
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2)); res = {}
for w, (fit, v) in b.windows.items():
    dev = "cuda:0" if w == "A" else "cuda:1"; excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    R = {n: ranks(np.load(f"cache/{f}_{w}.npy"), excl) for n, f in dict(sl="sl_lw.5", sa="sas_rin_t4", va="vae_vae", gc="m_gcn_ssm256_ep600", fa="fae3", sk="m_sknn_d").items()}
    en = ease_neg(fit, dev); np.save(f"cache/m_ease_neg_{w}.npy", en); R["ea"] = ranks(en, excl)
    Wt = dict(sl=1, sa=1, va=.5, gc=.5, ea=.5, fa=1, sk=.5)
    mix = lambda R: sum(Wt[k] / (60 + R[k]) for k in Wt)
    res[w, "base (ens7+negEASE)"] = per_user_ndcg(topk(mix(R), excl), T)
    m = SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11, low_w=0.5, device=dev).fit(fit)
    best = {}
    for neg, thr in ((.25, 2.5), (.5, 2.5), (1, 2.5), (.5, 3), (.5, 2), (2, 2.5)):
        s = np.asarray(sl_profile(fit, neg, thr)[b.users] @ m.B); np.save(f"cache/m_sl_neg{neg}_t{thr}_{w}.npy", s)
        res[w, f"SLIST neg={neg} thr<={thr}"] = per_user_ndcg(topk(mix(dict(R, sl=ranks(s, excl))), excl), T)
        s2 = sknn(fit, neg, thr, dev); np.save(f"cache/m_sknn_neg{neg}_t{thr}_{w}.npy", s2)
        res[w, f"SeqKNN neg={neg} thr<={thr}"] = per_user_ndcg(topk(mix(dict(R, sk=ranks(s2, excl))), excl), T)
        res[w, f"both neg={neg} thr<={thr}"] = per_user_ndcg(topk(mix(dict(R, sl=ranks(s, excl), sk=ranks(s2, excl))), excl), T)
    del m; torch.cuda.empty_cache()
ref = "base (ens7+negEASE)"
for n in dict.fromkeys(k[1] for k in res):
    dB, dA = Bench.paired(res["B", n], res["B", ref]), Bench.paired(res["A", n], res["A", ref])
    print(f"{n:28s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})", flush=True)
