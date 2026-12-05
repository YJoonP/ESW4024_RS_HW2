import numpy as np, pandas as pd, itertools
from rs.common import load, Bench, topk, per_user_ndcg
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


res, bk = {}, {}
grid = [(wsl, wsa, wt) for wsl in (0.5, 1, 1.5) for wsa in (0.5, 1, 1.5) for wt in (0.25, 0.5, 1.0)]
for w, (fit, v) in b.windows.items():
    excl = b.excl[w]
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    rk = lambda f: ranks(np.load(f), excl)
    r_sl, r_sa = rk(f"cache/sl_lw.5_{w}.npy"), rk(f"cache/sas_rin_t4_{w}.npy")
    r_t = [rk(f"cache/{n}_{w}.npy") for n in ("vae_vae", "m_gcn_ssm256_ep600", "m_ease_liked_l100")]
    nh = fit.groupby("userId").size().reindex(b.users).to_numpy()
    bk[w] = np.digitize(nh, [30, 100])
    for c in grid:
        res[w, c] = per_user_ndcg(topk(c[0] / (60 + r_sl) + c[1] / (60 + r_sa) + sum(c[2] / (60 + r) for r in r_t), excl), T)
names = ["hist<30", "30-100", ">=100"]
for k in range(3):
    print(f"--- bucket {names[k]}: users A={np.sum(bk['A'] == k)} B={np.sum(bk['B'] == k)}")
    rows = []
    for c in grid:
        a, bb = np.nanmean(res["A", c][bk["A"] == k]), np.nanmean(res["B", c][bk["B"] == k])
        rows.append((c, a, bb))
    ref = [r for r in rows if r[0] == (1, 1, 0.5)][0]
    for c, a, bb in sorted(rows, key=lambda r: -(r[1] + r[2]))[:5]:
        print(f"  (sl,sa,taste)={c}: A={a:.4f} ({a - ref[1]:+.4f}) B={bb:.4f} ({bb - ref[2]:+.4f})")
    print(f"  current (1,1,0.5): A={ref[1]:.4f} B={ref[2]:.4f}")
# cross-validated bucket choice: choose per-bucket best on one window, test on other
for a, c in (("B", "A"), ("A", "B")):
    tot = np.full(len(b.users), np.nan)
    for k in range(3):
        best = max(grid, key=lambda g: np.nanmean(res[a, g][bk[a] == k]))
        tot[bk[c] == k] = res[c, best][bk[c] == k]
    d = Bench.paired(tot, res[c, (1, 1, 0.5)])
    print(f"per-bucket weights chosen on {a}, tested on {c}: {np.nanmean(tot):.4f} ({d[0]:+.4f}±{d[1]:.4f})")
