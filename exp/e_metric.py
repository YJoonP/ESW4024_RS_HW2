"""Which NDCG definition makes A track public best? Configs = all past ensemble submissions we can reproduce on A."""
import sys
sys.argv = [sys.argv[0]]
from ev8 import *
import ev8
D = {"A": W("A"), "B": W("B")}
TASTE = ("va", "gc", "ea")
def score(d, wts, names=AB, rules=()):
    n = torch.tensor(d.fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
    s = 0
    for m, a in wts.items():
        if not a: continue
        f = torch.full_like(n, a)
        for lo, hi, ms, x in rules:
            if m in ms: f = torch.where((n >= lo) & (n < hi), f * x, f)
        s = s + f / (60 + d.rank(names[m]))
    return s
AB2 = dict(AB); AB2["ea"] = "m_ease_liked_l100"
LR = [(0, 20, TASTE, .5), (200, 1e9, TASTE, 1.5)]
CF = [("E3", dict(sl=1, sa=1, va=.5), AB, (), 0.16093),
      ("E4", dict(sl=1, sa=1, va=.5, gc=.5), AB, (), 0.16595),
      ("E5", dict(sl=1, sa=1, va=.5, gc=.5, ea=.5), AB2, (), 0.16946),
      ("E6", dict(W0), AB2, (), 0.17126),
      ("E7", dict(W0), AB, (), 0.17338),
      ("taste-only", dict(va=1, gc=1, ea=1), AB2, (), 0.13363),
      ("len", dict(W0), AB, LR, 0.17411),
      ("light.5", dict(W0), AB, [(0, 20, TASTE, .5)], 0.17369),
      ("light0_heavy2", dict(W0), AB, [(0, 20, TASTE, 0.), (200, 1e9, TASTE, 2.)], 0.17405),
      ("light.25_heavy2", dict(W0), AB, [(0, 20, TASTE, .25), (200, 1e9, TASTE, 2.)], 0.17306),
      ("sk.5_len", dict(W0, sk=.25), AB, LR, 0.17034),
      ("sk1.5_len", dict(W0, sk=.75), AB, LR, 0.17229),
      ("sk2_len", dict(W0, sk=1.0), AB, LR, 0.16860),
      ("extrap_len", dict(W0, sa=1.25, va=.625, gc=.75, ea=.625, sk=.25), AB, LR, 0.17072)]
def metrics(d, s):
    top = s.masked_fill(d.excl, -float("inf")).topk(20, 1).indices
    hit = d.T.gather(1, top); nt = d.T.sum(1); ok = nt > 0
    dcg = (hit * disc).sum(1)
    cum = torch.cumsum(1 / torch.log2(torch.arange(2, ni + 2, device=DEV, dtype=torch.float32)), 0)
    out = {}
    out["idcg=min(n,20)"] = (dcg / d.idcg)[ok].mean().item()
    out["idcg=all n"] = (dcg / cum[(nt - 1).clamp(min=0).long()])[ok].mean().item()
    out["idcg=20 fixed"] = (dcg / disc.sum())[ok].mean().item()
    out["recall@20"] = (hit.sum(1) / nt)[ok].mean().item()
    out["precision@20"] = (hit.sum(1) / 20)[ok].mean().item()
    out["hit-rate@20"] = (hit.sum(1) > 0).float()[ok].mean().item()
    out["micro dcg/idcg"] = (dcg[ok].sum() / d.idcg[ok].sum()).item()
    return out
pub = np.array([c[4] for c in CF])
for w in ("A", "B"):
    V = [metrics(D[w], score(D[w], wts, names, rules)) for _, wts, names, rules, _ in CF]
    print(f"== window {w}")
    for k in V[0]:
        v = np.array([x[k] for x in V])
        s = (pub @ v) / (v @ v); rm = np.sqrt(((pub - s * v) ** 2).mean())
        r_all = np.corrcoef(pub, v)[0, 1]
        sub = [i for i, c in enumerate(CF) if c[0] not in ("taste-only", "E3", "E4", "E5")]
        r_sub = np.corrcoef(pub[sub], v[sub])[0, 1]
        print(f"  {k:16s} scale {s:.3f} rmse {rm:.5f} corr(all14) {r_all:.3f} corr(10 near-final) {r_sub:+.3f}", flush=True)
