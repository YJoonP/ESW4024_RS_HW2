import sys, json
import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg
from rs.models import SLIST

tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
THR = (0.5, 3.5, 4.0)
tg = {}
for w, (_, v) in b.windows.items():
    for t in THR:
        g = v[v.rating >= t].groupby("userId").movieId.apply(set)
        tg[w, t] = [g.get(u, set()) for u in b.users]
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
base_kw = dict(alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11)
variants = json.loads(sys.argv[1])
dev = sys.argv[2] if len(sys.argv) > 2 else "cuda:0"
base = None
for name, kw in variants:
    kw = dict(base_kw, device=dev, **kw)
    res = {}
    for w, (fit, _) in b.windows.items():
        recs = topk(SLIST(nu, ni, **kw).fit(fit).score(b.users), b.excl[w])
        for t in THR:
            res[w, t] = per_user_ndcg(recs, tg[w, t])
    if base is None:
        base = res
    out = f"{name:34s}"
    for t in THR:
        dA, dB = Bench.paired(res['A', t], base['A', t]), Bench.paired(res['B', t], base['B', t])
        out += f" | r>={t}: B={np.nanmean(res['B', t]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', t]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})"
    print(out, flush=True)
