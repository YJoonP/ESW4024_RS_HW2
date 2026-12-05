import numpy as np, pandas as pd
from rs.common import load, Bench, topk, per_user_ndcg
from rs.models import SLIST
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


res = {}
for w, (fit, v) in b.windows.items():
    excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set)
    T = [g.get(u, set()) for u in b.users]
    try:
        sl = SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11, low_w=0.5, device="cuda:0" if w == "A" else "cuda:1").fit(fit).score(b.users)
    except RuntimeError:
        sl = SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11, low_w=0.5, device="cpu").fit(fit).score(b.users)
    base = 1 / (60 + ranks(sl, excl)) + 1 / (60 + ranks(np.load(f"cache/sas_rin_t4_{w}.npy"), excl))
    np.save(f"cache/rrf_base_{w}.npy", base.astype(np.float32))
    liked = (fit.rating >= 4).to_numpy().astype(float)
    cnt = np.bincount(fit.movieId, minlength=ni); lk = np.bincount(fit.movieId, weights=liked, minlength=ni)
    mu = liked.mean()
    ub = fit.assign(l=liked).groupby("userId").l.agg(["sum", "count"]).reindex(b.users).fillna(0)
    res[w, "base"] = per_user_ndcg(topk(base, excl), T)
    for a in (5, 20):
        q = (lk + a * mu) / (cnt + a)
        for gam in (0.5, 1.0, 2.0):
            res[w, f"x item like-rate^{gam} (a={a})"] = per_user_ndcg(topk(base * q[None, :] ** gam, excl), T)
        # user-adjusted: logit(q_item) + logit(user rate) - logit(mu)
        qu = (ub["sum"].to_numpy() + 10 * mu) / (ub["count"].to_numpy() + 10)
        lg = lambda x: np.log(x / (1 - x))
        p = 1 / (1 + np.exp(-(lg(np.clip(q, .02, .98))[None, :] + lg(np.clip(qu, .02, .98))[:, None] - lg(mu))))
        for gam in (1.0, 2.0):
            res[w, f"x P(like|user,item)^{gam} (a={a})"] = per_user_ndcg(topk(base * p ** gam, excl), T)
for n in dict.fromkeys(k[1] for k in res):
    dB, dA = Bench.paired(res["B", n], res["B", "base"]), Bench.paired(res["A", n], res["A", "base"])
    print(f"{n:36s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})")
