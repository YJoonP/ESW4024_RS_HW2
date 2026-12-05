import sys, json
import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg
from rs.models import SLIST
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
dev = sys.argv[2]


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


ctx = {}
for w, (fit, v) in b.windows.items():
    excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    rest = 1 / (60 + ranks(np.load(f"cache/sas_rin_t4_{w}.npy"), excl)) + sum(0.5 / (60 + ranks(np.load(f"cache/{n}_{w}.npy"), excl)) for n in ("vae_vae", "m_gcn_ssm256_ep600", "m_ease_liked_l100"))
    r0 = ranks(np.load(f"cache/sl_lw.5_{w}.npy"), excl)
    nh = fit.groupby("userId").size().reindex(b.users).to_numpy()
    ctx[w] = (excl, T, rest, per_user_ndcg(topk(rest + 1 / (60 + r0), excl), T), per_user_ndcg(topk(r0 * -1.0, excl), T), nh >= 80)
for name, kw in json.loads(sys.argv[1]):
    out = f"{name:30s}"
    for w, (fit, _) in b.windows.items():
        excl, T, rest, base, base_alone, heavy = ctx[w]
        s = SLIST(nu, ni, **dict(dict(alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11, low_w=0.5, device=dev), **kw)).fit(fit).score(b.users)
        np.save(f"cache/sl_{name.replace(' ', '_')}_{w}.npy", s)
        r = ranks(s, excl); alone = per_user_ndcg(topk(-r, excl), T); e = per_user_ndcg(topk(rest + 1 / (60 + r), excl), T)
        d, da = Bench.paired(e, base), Bench.paired(alone, base_alone)
        dh = Bench.paired(e[heavy], base[heavy])
        out += f" | {w}: alone {np.nanmean(alone):.4f} ({da[0]:+.4f}±{da[1]:.4f}) ens {np.nanmean(e):.4f} ({d[0]:+.4f}±{d[1]:.4f}) heavy-users ens ({dh[0]:+.4f}±{dh[1]:.4f})"
    print(out, flush=True)
