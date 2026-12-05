"""Per-user member reliability from the user's own earlier window.
Eval A using reliability from B; eval B using reliability pooled over C1..C6. Base = ensemble + length rule."""
from ev8 import *
D = load_all(WIN)
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None] for w in WIN}
INV = {w: {m: 1 / (60 + D[w].rank(AB[m])) for m in MODELS} for w in WIN}
TASTE = ("va", "gc", "ea")
def lenf(w, m):
    f = torch.full_like(N[w], W0[m])
    if m in TASTE: f = torch.where(N[w] < 20, f * .5, f); f = torch.where(N[w] >= 200, f * 1.5, f)
    return f
def logrank_stats(ws):
    """per user, per member: sum of log rank over liked targets, and count."""
    S = {m: torch.zeros(len(U), device=DEV) for m in MODELS}; C = torch.zeros(len(U), device=DEV)
    for w in ws:
        T = D[w].T
        for m in MODELS:
            S[m] += (torch.log(D[w].rank(AB[m])) * T).sum(1)
        C += T.sum(1)
    return S, C
REL = {"A": logrank_stats(["B"]), "B": logrank_stats(CW)}
def factors(w, eta, k):
    S, C = REL[w]
    gm = {m: (S[m].sum() / C.sum()) for m in MODELS}
    r = {m: (S[m] + k * gm[m]) / (C + k) for m in MODELS}
    mean = sum(r.values()) / len(MODELS)
    return {m: torch.exp(-eta * (r[m] - mean))[:, None] for m in MODELS}
ref = {w: D[w].nd(sum(lenf(w, m) * INV[w][m] for m in MODELS)) for w in ("A", "B")}
for k in (2.0, 5.0, 20.0):
    for eta in (0.25, 0.5, 1.0, 2.0):
        out = []
        for w in ("A", "B"):
            F = factors(w, eta, k)
            v = D[w].nd(sum(lenf(w, m) * F[m] * INV[w][m] for m in MODELS))
            d = (v - ref[w])[~torch.isnan(ref[w])]
            out.append(f"{w}: {d.mean().item():+.4f}±{d.std().item()/len(d)**.5:.4f}")
        print(f"k{k} eta{eta}: " + " | ".join(out), flush=True)
