"""Per-user weights by fit length: reduce sequential members for heavy users."""
from ev8 import *
D = load_all()
ref = {w: D[w].nd(D[w].rrf()) for w in WIN}
def rrf_u(d, rules):
    n = torch.tensor(d.fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
    s = 0
    for m, a in W0.items():
        wt = torch.full_like(n, a)
        for (lo, hi, mm, f) in rules:
            if mm == m: wt = torch.where((n >= lo) & (n < hi), a * f, wt)
        s = s + wt / (60 + d.rank(AB[m]))
    return s
V = {
    "sl0 n>=200": [(200, 1e9, "sl", 0.0)],
    "sl.5 n>=200": [(200, 1e9, "sl", 0.5)],
    "sl0 n>=150": [(150, 1e9, "sl", 0.0)],
    "sl0 n>=300": [(300, 1e9, "sl", 0.0)],
    "sl.5 n>=100": [(100, 1e9, "sl", 0.5)],
    "sl0 sa.5 n>=200": [(200, 1e9, "sl", 0.0), (200, 1e9, "sa", 0.5)],
    "sl0 n>=200 + taste.5 n<20": [(200, 1e9, "sl", 0.0), (0, 20, "va", 0.5), (0, 20, "gc", 0.5), (0, 20, "ea", 0.5)],
}
for k, r in V.items():
    print(f"{k:28s}", summ(D, lambda d: d.nd(rrf_u(d, r)), ref)[1], flush=True)
