import numpy as np, pandas as pd
from rs.common import load, Bench, topk, per_user_ndcg
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
for w in ("A", "B"):
    fit, val = b.windows[w]; excl, T = b.excl[w], b.targets[w]
    n = fit.groupby("userId").size().reindex(b.users).to_numpy()
    pos, item = fit.time_idx.to_numpy(), fit.movieId.to_numpy()
    pop = np.bincount(item, minlength=ni).astype(float)
    res = {"pop": per_user_ndcg(topk(np.tile(pop, (len(n), 1)), excl), T, full_idcg=True)}
    for name, lo, hi in [("pos[n, 1.25n]", 1.0, 1.25), ("pos[n, 1.5n]", 1.0, 1.5), ("pos[0.8n, 1.5n]", 0.8, 1.5), ("pos[0.5n, 2n]", 0.5, 2.0), ("pos[n, 3n]", 1.0, 3.0)]:
        S = np.zeros((len(n), ni))
        for k, m in enumerate(n):
            sel = (pos >= lo * m) & (pos <= max(hi * m, m + 10))
            S[k] = np.bincount(item[sel], minlength=ni) + 1e-3 * pop
        res[name] = per_user_ndcg(topk(S, excl), T, full_idcg=True)
    print(f"window {w}: " + " | ".join(f"{k} {np.nanmean(v):.4f}" for k, v in res.items()), flush=True)
