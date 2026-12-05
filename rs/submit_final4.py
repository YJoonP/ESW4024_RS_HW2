import numpy as np
import pandas as pd
from rs.common import load, seen_mask, topk, OUT
from rs.extra import FutureAE, SeqKNN

tr, te, nu, ni = load()
U = te.userId.to_numpy()
excl = seen_mask(tr, U, ni)


def ranks(s):
    s = np.where(excl, -np.inf, s)
    r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


def z(s):
    s = np.where(excl, np.nan, s); return np.nan_to_num((s - np.nanmean(s, 1, keepdims=True)) / np.nanstd(s, 1, keepdims=True), nan=-1e9)


fa = sum(z(FutureAE(nu, ni, seed=s).fit(tr).score(U)) for s in range(3)); np.save("cache/full_fae3.npy", fa)
sk = SeqKNN(nu, ni).fit(tr).score(U); np.save("cache/full_sknn.npy", sk)
sl, sa, va, gc, ea = (np.load(f"cache/full_{n}.npy") for n in ("sl_lw.5", "sas_rin_t4", "vae", "gcn", "ease_liked"))
recs = topk(1 / (60 + ranks(sl)) + 1 / (60 + ranks(sa)) + 0.5 / (60 + ranks(va)) + 0.5 / (60 + ranks(gc)) + 0.5 / (60 + ranks(ea))
            + 1 / (60 + ranks(fa)) + 0.5 / (60 + ranks(sk)), excl)
path = OUT / "ens7_fae_sknn.csv"
pd.DataFrame({"id": te.id, "recommendations": [" ".join(map(str, r)) for r in recs]}).to_csv(path, index=False)
s = pd.read_csv(path); ref = pd.read_csv("data/sample_submission.csv"); prev = pd.read_csv(OUT / "ens_slist_sasrec_vae_gcn_ease.csv")
ov = np.mean([len(set(a.split()) & set(b.split())) for a, b in zip(s.recommendations, prev.recommendations)])
print("wrote", path, s.shape, (s.id == ref.id).all(), s.recommendations.str.split().map(lambda r: len(set(r)) == 20).all(), f"overlap with previous submission: {ov:.1f}/20")
