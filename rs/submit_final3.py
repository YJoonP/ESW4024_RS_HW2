import numpy as np
import pandas as pd
from rs.common import load, seen_mask, topk, OUT
from rs.models import EASE

tr, te, nu, ni = load()
U = te.userId.to_numpy()
excl = seen_mask(tr, U, ni)


def ranks(s):
    s = np.where(excl, -np.inf, s)
    r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


ea = EASE(nu, ni, lam=100, min_rating=4.0).fit(tr).score(U)
np.save("cache/full_ease_liked.npy", ea)
sl, sa, va, gc = (np.load(f"cache/full_{n}.npy") for n in ("sl_lw.5", "sas_rin_t4", "vae", "gcn"))
recs = topk(1 / (60 + ranks(sl)) + 1 / (60 + ranks(sa)) + 0.5 / (60 + ranks(va)) + 0.5 / (60 + ranks(gc)) + 0.5 / (60 + ranks(ea)), excl)
path = OUT / "ens_slist_sasrec_vae_gcn_ease.csv"
pd.DataFrame({"id": te.id, "recommendations": [" ".join(map(str, r)) for r in recs]}).to_csv(path, index=False)
s = pd.read_csv(path); ref = pd.read_csv("data/sample_submission.csv"); prev = pd.read_csv(OUT / "ens_slist_sasrec_vae_gcn.csv")
ov = np.mean([len(set(a.split()) & set(b.split())) for a, b in zip(s.recommendations, prev.recommendations)])
print("wrote", path, s.shape, (s.id == ref.id).all(), s.recommendations.str.split().map(lambda r: len(set(r)) == 20).all(), f"overlap with previous submission: {ov:.1f}/20")
