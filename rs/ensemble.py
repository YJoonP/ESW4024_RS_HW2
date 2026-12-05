import json, sys
import numpy as np
from rs.common import load, ndcg_at_k, seen_mask, split, topk, OUT
from rs.models import EASE
from rs.neural import SASRec
import pandas as pd

train, test, n_users, n_items = load()
users = test.userId.to_numpy()
sas_kw = json.loads(sys.argv[1])
ease_kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].startswith("{") else dict(lam=200, tau=10)
dev = "cuda:0"


def z(s, excl):
    s = np.where(excl, np.nan, s.astype(np.float64))
    s = (s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9)
    return np.nan_to_num(s, nan=-1e9)


def scores(df):
    excl = seen_mask(df, users, n_items)
    e = z(EASE(n_users, n_items, **ease_kw).fit(df).score(users), excl)
    s = z(SASRec(n_users, n_items, device=dev, **sas_kw).fit(df).score(users), excl)
    return e, s, excl


fit_df, val_df = split(train, users, mode="last")
tgt = val_df.groupby("userId").movieId.apply(set)
targets = [tgt.get(u, set()) for u in users]
e, s, excl = scores(fit_df)
res = []
for w in np.round(np.arange(0, 1.01, 0.1), 2):
    v = ndcg_at_k(topk(w * s + (1 - w) * e, excl), targets)
    res.append((v, w))
    print(f"w_sasrec={w:.1f} val={v:.4f}", flush=True)
best_v, best_w = max(res)
print(f"best w_sasrec={best_w} val={best_v:.4f}", flush=True)

if "--submit" in sys.argv:
    e, s, excl = scores(train)
    recs = topk(best_w * s + (1 - best_w) * e, excl)
    path = OUT / f"ens_sasrec{best_w}_ease.csv"
    pd.DataFrame({"id": test.id, "recommendations": [" ".join(map(str, r)) for r in recs]}).to_csv(path, index=False)
    print("wrote", path)
