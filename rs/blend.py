import sys
import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg

tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
tag = sys.argv[1]
S = {w: np.load(f"cache/ens_{w}_{tag}.npz") for w in b.windows}


def ranks(s):
    r = np.empty_like(s, dtype=np.float64)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


def blends(w):
    sl, sa = S[w]["sl"], S[w]["sa"]
    rl, ra = ranks(sl), ranks(sa)
    out = {}
    for x in np.round(np.arange(0, 1.01, 0.1), 2):
        out[("z", x)] = (1 - x) * sl + x * sa
        out[("rrf", x)] = (1 - x) / (60 + rl) + x / (60 + ra)
    return out


res = {}
for w in b.windows:
    res[w] = {k: per_user_ndcg(topk(v, b.excl[w]), b.targets[w]) for k, v in blends(w).items()}
ref = ("z", 0.0)
for k in res["B"]:
    d = Bench.paired(res["B"][k], res["B"][ref])
    print(f"{k[0]:3s} w_sasrec={k[1]:.1f} B={np.nanmean(res['B'][k]):.4f} | vs SLIST {d[0]:+.4f}±{d[1]:.4f}")
best = max(res["B"], key=lambda k: np.nanmean(res["B"][k]))
d = Bench.paired(res["A"][best], res["A"][ref])
print(f"chosen on B: {best}; internal test A: blend={np.nanmean(res['A'][best]):.4f} SLIST={np.nanmean(res['A'][ref]):.4f} SASRec={np.nanmean(res['A'][('z', 1.0)]):.4f} diff={d[0]:+.4f}±{d[1]:.4f}")
