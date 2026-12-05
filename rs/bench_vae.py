import sys, json
import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg
from rs.vae import MultVAE
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


for name, kw in json.loads(sys.argv[1]):
    out = f"{name:28s}"
    for w, (fit, v) in b.windows.items():
        excl = b.excl[w]
        g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
        s = MultVAE(nu, ni, device="cuda:0" if w == "A" else "cuda:1", **kw).fit(fit).score(b.users)
        np.save(f"cache/vae_{name.replace(' ', '_')}_{w}.npy", s)
        base = np.load(f"cache/rrf_base_{w}.npy").astype(np.float64)
        alone, b0 = per_user_ndcg(topk(s, excl), T), per_user_ndcg(topk(base, excl), T)
        out += f" | {w}: alone {np.nanmean(alone):.4f}"
        for wt in (0.25, 0.5):
            e = per_user_ndcg(topk(base + 2 * wt / (60 + ranks(s, excl)), excl), T); d = Bench.paired(e, b0)
            out += f", +ens(w={wt}) {np.nanmean(e):.4f} ({d[0]:+.4f}±{d[1]:.4f})"
    print(out, flush=True)
