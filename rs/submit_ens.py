import sys
import numpy as np
import pandas as pd
from rs.common import load, seen_mask, topk, OUT
from rs.models import SLIST
from rs.neural import SASRec

tr, te, nu, ni = load()
U = te.userId.to_numpy()
excl = seen_mask(tr, U, ni)
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
tmr = float(sys.argv[1]) if len(sys.argv) > 1 else None
w = 0.5


def ranks(s):
    s = np.where(excl, -np.inf, s)
    r = np.empty_like(s, dtype=np.float64)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


def zmean(scores):
    out = []
    for s in scores:
        s = np.where(excl, np.nan, s.astype(np.float64))
        out.append((s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9))
    return np.nan_to_num(np.mean(out, 0), nan=-1e9)


sl = SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11, target_min_rating=tmr).fit(tr).score(U)
sa = zmean([SASRec(nu, ni, device="cuda:0", seed=s, epochs=1100, lr=0.003, dropout=0.3, horizon=5).fit(tr).score(U) for s in (0, 1, 2)])
recs = topk((1 - w) / (60 + ranks(sl)) + w / (60 + ranks(sa)), excl)
name = "ens_rrf_slist_sasrec" + ("" if tmr is None else f"_r{tmr}")
path = OUT / f"{name}.csv"
pd.DataFrame({"id": te.id, "recommendations": [" ".join(map(str, r)) for r in recs]}).to_csv(path, index=False)
s = pd.read_csv(path); ref = pd.read_csv("data/sample_submission.csv")
print("wrote", path, s.shape, (s.id == ref.id).all(), s.recommendations.str.split().map(lambda r: len(set(r)) == 20).all())
