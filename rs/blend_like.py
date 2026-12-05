import itertools
import numpy as np
from pathlib import Path
from rs.common import load, Bench, topk, per_user_ndcg
from rs.models import SLIST

tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
cache = Path(__file__).resolve().parent.parent / "cache"
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
THR = (4.0, 3.5)
SL = {"sl": {}, "sl_lw.5": dict(low_w=0.5), "sl_t4_lw.5": dict(target_min_rating=4.0, low_w=0.5),
      "sl_t4_lw.5_l3.5": dict(target_min_rating=4.0, low_w=0.5, like_thr=3.5),
      "sl_t4_lw.5_l3.5_h.25": dict(target_min_rating=4.0, low_w=0.5, like_thr=3.5, horizon=0.25)}
SA = ["base"] + sorted(f.name[4:-6] for f in cache.glob("sas_*_A.npy"))


def ranks(s, excl):
    s = np.where(excl, -np.inf, s)
    r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


res = {}
for w, (fit, v) in b.windows.items():
    excl = b.excl[w]
    tg = {}
    for t in THR:
        g = v[v.rating >= t].groupby("userId").movieId.apply(set)
        tg[t] = [g.get(u, set()) for u in b.users]
    R = {n: ranks(SLIST(nu, ni, **dict(dict(alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11), **kw)).fit(fit).score(b.users), excl)
         for n, kw in SL.items()}
    for n in SA:
        R[n] = ranks(np.load(cache / f"ens_{w}_0-1-2.npz")["sa"] if n == "base" else np.load(cache / f"sas_{n}_{w}.npy"), excl)
    combos = {n: [n] for n in R}
    for s, a in itertools.product(SL, SA):
        combos[f"{s} + {a}"] = [s, a]
    for s in ("sl_lw.5", "sl_t4_lw.5_l3.5"):
        for a1, a2 in itertools.combinations(SA, 2):
            combos[f"{s} + {a1} + {a2}"] = [s, a1, a2]
    for c, parts in combos.items():
        recs = topk(sum(1.0 / (60 + R[p]) for p in parts), excl)
        for t in THR:
            res[c, w, t] = per_user_ndcg(recs, tg[t])
ref = "sl_lw.5 + rin_t4"
names = sorted(dict.fromkeys(k[0] for k in res), key=lambda c: -np.nanmean(res[c, "B", 4.0]))
for c in names:
    out = f"{c:44s}"
    for t in THR:
        dB, dA = Bench.paired(res[c, 'B', t], res[ref, 'B', t]), Bench.paired(res[c, 'A', t], res[ref, 'A', t])
        out += f" | r>={t}: B={np.nanmean(res[c, 'B', t]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res[c, 'A', t]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})"
    print(out)
