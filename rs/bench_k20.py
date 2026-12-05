import sys, json
import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg
from rs.models import SLIST

tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
base_kw = dict(alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11)
dev = sys.argv[2]
base = None
for name, kw in json.loads(sys.argv[1]):
    kw = dict(base_kw, device=dev, **kw)
    if "cuts" in kw: kw["cuts"] = tuple(kw["cuts"])
    res = {}
    for w, (fit, _) in b.windows.items():
        recs = topk(SLIST(nu, ni, **kw).fit(fit).score(b.users), b.excl[w])
        res[w, 0] = per_user_ndcg(recs, b.targets[w]); res[w, 1] = per_user_ndcg(recs, b.targets[w], full_idcg=True)
    base = base or res
    dB, dA = Bench.paired(res['B', 1], base['B', 1]), Bench.paired(res['A', 1], base['A', 1])
    print(f"{name:26s} | kaggle-style: B={np.nanmean(res['B', 1]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', 1]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f}) | old: B={np.nanmean(res['B', 0]):.4f} A={np.nanmean(res['A', 0]):.4f}", flush=True)
