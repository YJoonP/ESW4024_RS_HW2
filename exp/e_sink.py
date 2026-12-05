"""Add many new diverse members at small weights at once (A, A2)."""
from ev8 import *
WS = ["A", "A2"]
D = load_all(WS)
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None] for w in WS}
INV = {w: {m: 1 / (60 + D[w].rank(AB[m])) for m in MODELS} for w in WS}
TASTE = ("va", "gc", "ea")
def lenf(w, m, a):
    f = torch.full_like(N[w], a)
    if m in TASTE: f = torch.where(N[w] < 20, f * .5, f); f = torch.where(N[w] >= 200, f * 1.5, f)
    return f
def ens(w, extras):
    s = sum(lenf(w, m, W0[m]) * INV[w][m] for m in MODELS)
    for nm, a, taste in extras:
        s = s + (lenf(w, "ea", a) if taste else a) / (60 + D[w].rank(nm))
    return s
ref = {w: D[w].nd(ens(w, [])) for w in WS}
SEQ = ["conv_b", "fp_a", "tr_a", "ssept_p0.3", "srgnn"]
TST = ["sg_e.1_c.2", "slim_l5", "ngcf", "dae", "fism"]
for a in (0.05, 0.1, 0.2):
    for tag, ex in (("seq5", [(n, a, False) for n in SEQ]), ("taste5", [(n, a, True) for n in TST]),
                    ("all10", [(n, a, False) for n in SEQ] + [(n, a, True) for n in TST])):
        o, s = summ(D, lambda d, ex=ex: d.nd(ens(d.w, ex)), ref, ws=WS)
        print(f"{tag:7s} each w{a}: {s}", flush=True)
