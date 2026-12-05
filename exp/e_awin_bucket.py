"""Per-length-bucket weights tuned on A-like windows only, leave-one-A-out."""
from ev8 import *
AW = ["A", "A2", "A3", "A4"]
D = load_all(AW)
EDG = [0, 20, 40, 80, 200, 1e9]
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32) for w in AW}
INV = {w: {m: 1 / (60 + D[w].rank(AB[m])) for m in MODELS} for w in AW}
ref = {w: D[w].nd(D[w].rrf()) for w in AW}
TASTE = ("va", "gc", "ea")
def lr_mult(w):
    n = N[w][:, None]; out = {}
    for m in MODELS:
        f = torch.ones_like(n)
        if m in TASTE: f = torch.where(n < 20, f * .5, f); f = torch.where(n >= 200, f * 1.5, f)
        out[m] = f
    return out
LRM = {w: lr_mult(w) for w in AW}
lr_nd = {w: D[w].nd(sum(W0[m] * LRM[w][m] * INV[w][m] for m in MODELS)) for w in AW}
MULT = (0.0, 0.5, 0.75, 1.0, 1.5, 2.0)
def nd_b(w, wts):
    return D[w].nd(sum(W0[m] * wts[m] * INV[w][m] for m in MODELS))
def obj(wts, ws, k):
    out = []
    for w in ws:
        mk = (N[w] >= EDG[k]) & (N[w] < EDG[k + 1]) & ~torch.isnan(ref[w])
        out.append((nd_b(w, wts) - ref[w])[mk])
    return torch.cat(out).sum().item()
def fit(ws, k):
    wts = {m: 1.0 for m in MODELS}; best = obj(wts, ws, k)
    for _ in range(2):
        for m in MODELS:
            for g in MULT:
                t = dict(wts, **{m: g}); v = obj(t, ws, k)
                if v > best + 1e-6: best, wts = v, t
    return wts
held, held_lr = [], []
for h in AW:
    tr = [x for x in AW if x != h]; v = ref[h].clone()
    for k in range(len(EDG) - 1):
        wts = fit(tr, k); mk = (N[h] >= EDG[k]) & (N[h] < EDG[k + 1])
        v = torch.where(mk, nd_b(h, wts), v)
    d = v - ref[h]; ok = ~torch.isnan(d); held.append(d[ok]); held_lr.append((lr_nd[h] - ref[h])[ok])
    print(f"LOAO {h}: bucket-tuned {d[ok].mean().item():+.4f}±{d[ok].std().item()/ok.sum().item()**.5:.4f} | length rule {(lr_nd[h]-ref[h])[ok].mean().item():+.4f}", flush=True)
a, b2 = torch.cat(held), torch.cat(held_lr); dd = a - b2
print(f"pooled bucket-tuned {a.mean().item():+.4f}±{a.std().item()/len(a)**.5:.4f} | length rule {b2.mean().item():+.4f} | tuned minus rule {dd.mean().item():+.4f}±{dd.std().item()/len(dd)**.5:.4f}")
for k in range(len(EDG) - 1):
    print(f"bucket [{EDG[k]},{EDG[k+1]}) fit on all A-like:", fit(AW, k), flush=True)
