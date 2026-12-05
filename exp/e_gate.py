"""Smooth per-user member weights: w_m(u) = W0_m * exp(beta_m * z_u), z_u = (log n_u - log 50) / log 4.
beta fitted by coordinate search; leave-one-window-out (LOWO) check."""
from ev8 import *
D = load_all()
Z = {}
for w in WIN:
    n = torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
    Z[w] = (torch.log(n) - np.log(50)) / np.log(4)
INV = {w: {m: 1 / (60 + D[w].rank(AB[m])) for m in MODELS} for w in WIN}
ref = {w: D[w].nd(D[w].rrf()) for w in WIN}
def nd_beta(w, beta):
    s = sum(W0[m] * torch.exp(beta[m] * Z[w]) * INV[w][m] for m in MODELS)
    return D[w].nd(s)
def obj(beta, ws):
    return torch.cat([(nd_beta(w, beta) - ref[w])[~torch.isnan(ref[w])] for w in ws]).mean().item()
GRID = (-1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5)
def fit(ws, passes=2):
    beta = {m: 0.0 for m in MODELS}; best = obj(beta, ws)
    for _ in range(passes):
        for m in MODELS:
            for g in GRID:
                b2 = dict(beta, **{m: g}); v = obj(b2, ws)
                if v > best + 1e-6: best, beta = v, b2
    return beta, best
beta_all, v = fit(WIN)
print("fit on all 8:", {m: beta_all[m] for m in MODELS}, f"in-sample {v:+.4f}", flush=True)
print("   ", summ(D, lambda d: nd_beta(d.w, beta_all), ref)[1], flush=True)
held = []
for w in WIN:
    b, _ = fit([x for x in WIN if x != w])
    d = nd_beta(w, b) - ref[w]; d = d[~torch.isnan(d)]; held.append(d)
    print(f"LOWO {w}: held-out {d.mean().item():+.4f}±{d.std().item()/len(d)**.5:.4f} beta", {m: b[m] for m in MODELS}, flush=True)
hh = torch.cat(held); print(f"LOWO pooled held-out {hh.mean().item():+.4f}±{hh.std().item()/len(hh)**.5:.4f}", flush=True)
