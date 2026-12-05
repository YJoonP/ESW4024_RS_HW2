"""Evaluate on A-like windows (A, A2, A3, A4): length rule, sk curve, member curves, LOAO weight tuning."""
from ev8 import *
AW = ["A", "A2", "A3", "A4"]
D = load_all(AW)
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None] for w in AW}
INV = {w: {m: 1 / (60 + D[w].rank(AB[m])) for m in MODELS} for w in AW}
ref = {w: D[w].nd(D[w].rrf()) for w in AW}
TASTE = ("va", "gc", "ea")
LR = [(0, 20, TASTE, .5), (200, 1e9, TASTE, 1.5)]
def score(w, mult=None, rules=()):
    s = 0
    for m in MODELS:
        wt = torch.full_like(N[w], W0[m] * (mult or {}).get(m, 1.0))
        for lo, hi, ms, f in rules:
            if m in ms: wt = torch.where((N[w] >= lo) & (N[w] < hi), wt * f, wt)
        s = s + wt * INV[w][m]
    return s
def rep(tag, mult=None, rules=()):
    o, s = summ(D, lambda d: d.nd(score(d.w, mult, rules)), ref, ws=AW)
    print(f"{tag:26s} {s}", flush=True)
print("base:", " ".join(f"{w}:{torch.nanmean(ref[w]).item():.4f}" for w in AW), flush=True)
rep("length rule", None, LR)
for f in (0.5, 1.5, 2.0):
    rep(f"sk x{f} + len", {"sk": f}, LR)
for f in (0.75, 1.25, 1.5):
    rep(f"taste x{f} + len", {m: f for m in TASTE}, LR)
G = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
print("member curves on A-like (gain x1e-3, others at W0, with length rule):", G)
for m in MODELS:
    cur = []
    for g in G:
        dd = torch.cat([(D[w].nd(score(w, {m: g}, LR)) - ref[w])[~torch.isnan(ref[w])] for w in AW]).mean().item()
        cur.append(dd * 1e3)
    print(f"  {m}: " + " ".join(f"{c:+.1f}" for c in cur), flush=True)
def obj(mult, ws):
    return torch.cat([(D[w].nd(score(w, mult, LR)) - ref[w])[~torch.isnan(ref[w])] for w in ws]).mean().item()
def fit(ws):
    mult = {m: 1.0 for m in MODELS}; best = obj(mult, ws)
    for _ in range(2):
        for m in MODELS:
            for g in G:
                t = dict(mult, **{m: g}); v = obj(t, ws)
                if v > best + 1e-6: best, mult = v, t
    return mult
held = []
for h in AW:
    mult = fit([x for x in AW if x != h])
    d = (D[h].nd(score(h, mult, LR)) - ref[h]); d = d[~torch.isnan(d)]; held.append(d)
    print(f"LOAO {h}: {d.mean().item():+.4f}±{d.std().item()/len(d)**.5:.4f}", mult, flush=True)
hh = torch.cat(held); print(f"LOAO pooled {hh.mean().item():+.4f}±{hh.std().item()/len(hh)**.5:.4f} (vs length rule alone above)")
print("fit on all A-like:", fit(AW))
