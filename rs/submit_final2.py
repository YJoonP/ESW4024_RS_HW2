import numpy as np
import pandas as pd
from rs.common import load, seen_mask, topk, OUT
from rs.gcn import LightGCN

tr, te, nu, ni = load()
U = te.userId.to_numpy()
excl = seen_mask(tr, U, ni)


def ranks(s):
    s = np.where(excl, -np.inf, s)
    r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


def zmean(scores):
    out = []
    for s in scores:
        s = np.where(excl, np.nan, s.astype(np.float64))
        out.append((s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9))
    return np.nan_to_num(np.mean(out, 0), nan=-1e9)


gc = zmean([LightGCN(nu, ni, device=f"cuda:{s % 2}", seed=s, epochs=600, loss="ssm", n_neg=256).fit(tr).score(U) for s in (0, 1, 2)])
np.save("cache/full_gcn.npy", gc.astype(np.float32))
sl, sa, va = np.load("cache/full_sl_lw.5.npy"), np.load("cache/full_sas_rin_t4.npy"), np.load("cache/full_vae.npy")
recs = topk(1 / (60 + ranks(sl)) + 1 / (60 + ranks(sa)) + 0.5 / (60 + ranks(va)) + 0.5 / (60 + ranks(gc)), excl)
path = OUT / "ens_slist_sasrec_vae_gcn.csv"
pd.DataFrame({"id": te.id, "recommendations": [" ".join(map(str, r)) for r in recs]}).to_csv(path, index=False)
s = pd.read_csv(path); ref = pd.read_csv("data/sample_submission.csv"); prev = pd.read_csv(OUT / "ens_slist_sasrec_vae.csv")
ov = np.mean([len(set(a.split()) & set(b.split())) for a, b in zip(s.recommendations, prev.recommendations)])
print("wrote", path, s.shape, (s.id == ref.id).all(), s.recommendations.str.split().map(lambda r: len(set(r)) == 20).all(), f"overlap with previous submission: {ov:.1f}/20")
