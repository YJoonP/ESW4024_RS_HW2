"""Per-member weight curves on C (pooled), B, A separately (others fixed at W0)."""
from ev8 import *
D = load_all()
INV = {w: {m: 1 / (60 + D[w].rank(AB[m])) for m in MODELS} for w in WIN}
ref = {w: D[w].nd(D[w].rrf()) for w in WIN}
G = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
SETS = {"C": CW, "B": ["B"], "A": ["A"]}
def gain(mults, ws):
    out = []
    for w in ws:
        s = sum(W0[m] * mults.get(m, 1.0) * INV[w][m] for m in MODELS)
        d = D[w].nd(s) - ref[w]; out.append(d[~torch.isnan(d)])
    return torch.cat(out).mean().item()
for m in MODELS:
    line = [f"{m}:"]
    for nm, ws in SETS.items():
        cur = [gain({m: g}, ws) for g in G]
        best = G[int(np.argmax(cur))]
        line.append(f"{nm} best x{best} [" + " ".join(f"{c*1e3:+.1f}" for c in cur) + "]")
    print("  ".join(line), flush=True)
print("cells are gain x1e-3 for multipliers", G)
