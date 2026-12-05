"""Per-length-bucket member weights, coordinate search, leave-one-window-out check."""
from ev8 import *
D = load_all()
EDG = [0, 20, 200, 1e9]
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32) for w in WIN}
INV = {w: {m: 1 / (60 + D[w].rank(AB[m])) for m in MODELS} for w in WIN}
ref = {w: D[w].nd(D[w].rrf()) for w in WIN}
MULT = (0.0, 0.5, 1.0, 1.5, 2.0)
def nd_w(w, wts, mask):
    s = sum(W0[m] * wts[m] * INV[w][m] for m in MODELS)
    v = D[w].nd(s); return v[mask]
def obj(wts, ws, k):
    out = []
    for w in ws:
        mk = (N[w] >= EDG[k]) & (N[w] < EDG[k + 1])
        d = nd_w(w, wts, mk) - ref[w][mk]; out.append(d[~torch.isnan(d)])
    return torch.cat(out).sum().item()
def fit(ws, k, passes=2):
    wts = {m: 1.0 for m in MODELS}; best = obj(wts, ws, k)
    for _ in range(passes):
        for m in MODELS:
            for g in MULT:
                t = dict(wts, **{m: g}); v = obj(t, ws, k)
                if v > best + 1e-6: best, wts = v, t
    return wts
for k in range(3):
    W_all = fit(WIN, k)
    print(f"bucket [{EDG[k]},{EDG[k+1]}) fit on all 8:", W_all, flush=True)
tot = {w: ref[w].clone() for w in WIN}
for hold in WIN:
    tr_ws = [x for x in WIN if x != hold]
    v = ref[hold].clone()
    for k in range(3):
        wts = fit(tr_ws, k)
        mk = (N[hold] >= EDG[k]) & (N[hold] < EDG[k + 1])
        s = sum(W0[m] * wts[m] * INV[hold][m] for m in MODELS)
        v = torch.where(mk, D[hold].nd(s), v)
    tot[hold] = v
    d = (v - ref[hold]); d = d[~torch.isnan(d)]
    print(f"LOWO {hold}: {d.mean().item():+.4f}±{d.std().item()/len(d)**.5:.4f}", flush=True)
print("LOWO pooled:", summ(D, lambda d: tot[d.w], ref)[1])
