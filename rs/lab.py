import numpy as np, pandas as pd
from rs.common import load, Bench, seen_mask, per_user_ndcg

MODELS = ("sl", "sa", "va", "gc", "ea", "fa", "sk")
W0 = dict(sl=1.0, sa=1.0, va=0.5, gc=0.5, ea=0.5, fa=1.0, sk=0.5)
AB = dict(sl="sl_lw.5", sa="sas_rin_t4", va="vae_vae", gc="m_gcn_ssm256_ep600", ea="m_ease_neg", fa="fae3", sk="m_sknn_d")


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape, dtype=np.float32)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


class Lab:
    def __init__(self):
        self.tr, self.te, self.nu, self.ni = load()
        self.b = Bench(self.tr, self.te, self.ni, frac_range=(0.1, 0.3))
        self.users = self.b.users
        self.W = {}
        for w in ("A", "B"):
            fit, val = self.b.windows[w]
            excl = seen_mask(fit, self.users, self.ni)
            g = val[val.rating >= 4].groupby("userId").movieId.apply(set)
            T = [g.get(u, set()) for u in self.users]
            self.W[w] = dict(fit=fit, val=val, excl=excl, T=T)

    def member(self, name, w):
        return np.load(f"cache/{name}_{w}.npy")

    def base_rrf(self, w, weights=W0, names=AB):
        d = self.W[w]
        return sum(weights[m] / (60 + ranks(self.member(names[m], w), d["excl"])) for m in MODELS if weights[m])

    def nd(self, w, score):
        d = self.W[w]
        s = np.where(d["excl"], -np.inf, score)
        top = np.argsort(-s, 1)[:, :20]
        return per_user_ndcg(top, d["T"])
