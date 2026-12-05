import numpy as np, itertools
from rs.common import load, Bench, topk
from rs.models import EASE, SLIST
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
kw = dict(alpha=0.25, tau=10, lam=100, cuts=cuts)
pub = {"EASE": 0.11637, "EASE+tau": 0.12411, "SLIST h.25": 0.13189, "SLIST h.25 t3.5": 0.13315, "sl+sas": 0.14368, "sl_lw.5+sas_rin_t4": 0.15768}
disc = 1.0 / np.log2(np.arange(2, 22))


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


tot = {}
for w, (fit, val) in b.windows.items():
    excl = b.excl[w]
    sc = lambda m: m.fit(fit).score(b.users)
    sl, sl5 = ranks(sc(SLIST(nu, ni, horizon=0.11, **kw)), excl), ranks(sc(SLIST(nu, ni, horizon=0.11, low_w=0.5, **kw)), excl)
    sa, sat = ranks(np.load(f"cache/ens_{w}_0-1-2.npz")["sa"], excl), ranks(np.load(f"cache/sas_rin_t4_{w}.npy"), excl)
    recs = {"EASE": topk(sc(EASE(nu, ni, lam=200)), excl), "EASE+tau": topk(sc(EASE(nu, ni, lam=200, tau=10)), excl),
            "SLIST h.25": topk(sc(SLIST(nu, ni, horizon=0.25, **kw)), excl),
            "SLIST h.25 t3.5": topk(sc(SLIST(nu, ni, horizon=0.25, target_min_rating=3.5, **kw)), excl),
            "sl+sas": topk(1 / (60 + sl) + 1 / (60 + sa), excl), "sl_lw.5+sas_rin_t4": topk(1 / (60 + sl5) + 1 / (60 + sat), excl)}
    vg = {u: dict(zip(g.movieId, g.rating)) for u, g in val.groupby("userId")}
    for thr, idcg in itertools.product((0.5, 3.0, 3.5, 4.0, 4.5, 5.0), ("min", "k20")):
        out = []
        for n, R in recs.items():
            vals = []
            for u, r in zip(b.users, R):
                t = {i for i, x in vg.get(u, {}).items() if x >= thr}
                if t:
                    vals.append(sum(disc[k] for k, i in enumerate(r) if i in t) / disc[:20 if idcg == "k20" else min(len(t), 20)].sum())
            out.append(np.mean(vals))
        tot[w, thr, idcg] = np.array(out)
p = np.array(list(pub.values()))
print("public".ljust(28), " ".join(f"{x:.4f}" for x in p), " <-", list(pub))
for thr, idcg in itertools.product((0.5, 3.0, 3.5, 4.0, 4.5, 5.0), ("min", "k20")):
    o = (tot["A", thr, idcg] + tot["B", thr, idcg]) / 2
    scale = (o * p).sum() / (o * o).sum()
    print(f"thr={thr} idcg={idcg}".ljust(28), " ".join(f"{x:.4f}" for x in o), f"| abs_err={np.sqrt(np.mean((o / p - 1) ** 2)):.3f} shape_err={np.sqrt(np.mean((scale * o / p - 1) ** 2)):.3f} scale={scale:.2f}")
