import numpy as np, pandas as pd
from rs.common import load, Bench, topk, per_user_ndcg
from rs.models import EASE, SLIST, Popularity
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
out = {}
for w in ("A", "B"):
    fit, _ = b.windows[w]; excl, T = b.excl[w], b.targets[w]
    S = {"pop": Popularity(nu, ni).fit(fit).score(b.users),
         "EASE": EASE(nu, ni, lam=200).fit(fit).score(b.users),
         "EASE+tau10": EASE(nu, ni, lam=200, tau=10).fit(fit).score(b.users),
         "EASE+tau50": EASE(nu, ni, lam=200, tau=50).fit(fit).score(b.users),
         "SLIST": SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11).fit(fit).score(b.users),
         "SLIST tau30": SLIST(nu, ni, alpha=0.25, tau=30, lam=100, cuts=cuts, horizon=0.11).fit(fit).score(b.users),
         "SLIST tau3": SLIST(nu, ni, alpha=0.25, tau=3, lam=100, cuts=cuts, horizon=0.11).fit(fit).score(b.users),
         "SASRec": np.load(f"cache/ens_{w}_0-1-2.npz")["sa"]}
    nh = fit.groupby("userId").size().reindex(b.users).to_numpy()
    bk = pd.cut(nh, [0, 20, 40, 80, 160, 320, 5000])
    df = pd.DataFrame({n: per_user_ndcg(topk(s, excl), T, full_idcg=True) for n, s in S.items()})
    df["bucket"] = bk
    g = df.groupby("bucket").mean(); g.insert(0, "users", df.groupby("bucket").size())
    print(f"=== window {w}: kaggle-style NDCG by history length"); print(g.round(4).to_string()); print("ALL".ljust(14), df.drop(columns="bucket").mean().round(4).to_dict())
