import sys, json
import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


def make(kind, kw, dev):
    if kind == "gcn":
        from rs.gcn import LightGCN; return LightGCN(nu, ni, device=dev, **kw)
    if kind == "ease":
        from rs.models import EASE; return EASE(nu, ni, **kw)
    if kind == "bert":
        from rs.neural import BERT4Rec; return BERT4Rec(nu, ni, device=dev, **kw)
    if kind == "rp3":
        from rs.simple import RP3beta; return RP3beta(nu, ni, **kw)
    if kind == "uknn":
        from rs.simple import UserKNN; return UserKNN(nu, ni, **kw)
    if kind == "fae":
        from rs.extra import FutureAE; return FutureAE(nu, ni, device=dev, **kw)
    if kind == "sknn":
        from rs.extra import SeqKNN; return SeqKNN(nu, ni, device=dev, **kw)
    if kind == "gru":
        from rs.extra2 import GRU4Rec; return GRU4Rec(nu, ni, device=dev, **kw)
    if kind == "ials":
        from rs.extra2 import IALS; return IALS(nu, ni, device=dev, **kw)
    if kind == "fknn":
        from rs.extra2 import FutureKNN; return FutureKNN(nu, ni, device=dev, **kw)
    if kind == "fae2":
        from rs.extra import FutureAE2; return FutureAE2(nu, ni, device=dev, **kw)
    if kind == "sr":
        from rs.extra2 import SeqRules; return SeqRules(nu, ni, device=dev, **kw)
    raise ValueError(kind)


for name, kind, kw in json.loads(sys.argv[1]):
    out = f"{name:30s}"
    for w, (fit, v) in b.windows.items():
        excl = b.excl[w]
        g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
        s = make(kind, kw, "cuda:0" if w == "A" else "cuda:1").fit(fit).score(b.users)
        np.save(f"cache/m_{name.replace(' ', '_')}_{w}.npy", s)
        base = np.load(f"cache/rrf_base_{w}.npy").astype(np.float64) + sum(0.5 / (60 + ranks(np.load(f"cache/{n}_{w}.npy"), excl)) for n in ("vae_vae", "m_gcn_ssm256_ep600", "m_ease_neg", "m_sknn_d")) + 1 / (60 + ranks(np.load(f"cache/fae3_{w}.npy"), excl))
        alone, b0 = per_user_ndcg(topk(s, excl), T), per_user_ndcg(topk(base, excl), T)
        out += f" | {w}: alone {np.nanmean(alone):.4f} base {np.nanmean(b0):.4f}"
        for wt in (0.25, 0.5):
            e = per_user_ndcg(topk(base + wt / (60 + ranks(s, excl)), excl), T); d = Bench.paired(e, b0)
            out += f", +w={wt} ({d[0]:+.4f}±{d[1]:.4f})"
    print(out, flush=True)
