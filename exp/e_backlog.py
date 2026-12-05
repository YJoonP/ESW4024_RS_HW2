"""Backlog signal: items the EARLIER window's models (B, trained on fit_B) ranked high but the user had not rated by the end of fit_A.
Do they show up in A's held-out window more than A's own base says? Added to the A length-rule base with +/- weights (paired)."""
from ev8 import *
D = {"A": W("A"), "B": W("B")}; TASTE = ("va", "gc", "ea")
def base(d):
    n = torch.tensor(d.fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
    def lenf(m, a):
        f = torch.full_like(n, a)
        if m in TASTE: f = torch.where(n < 20, f * .5, f); f = torch.where(n >= 200, f * 1.5, f)
        return f
    return sum(lenf(m, W0[m]) / (60 + d.rank(AB[m])) for m in MODELS)
a, b = D["A"], D["B"]; ok = ~torch.isnan(a.idcg)
bA = base(a); bB = base(b)
rB = to_rank(bB, a.excl)              # B's ranking, items seen by end of fit_A pushed to the back
rA = to_rank(bA, a.excl)
n0 = a.nd(bA)
print(f"A base {n0[ok].mean().item():.4f} | B-model ranking evaluated on A val {a.nd(-rB)[ok].mean().item():.4f}", flush=True)
for wgt in (-0.5, -0.25, 0.25, 0.5, 1.0):
    v = a.nd(bA + wgt / (60 + rB)); d = (v - n0)[ok]
    print(f"add {wgt:+.2f}/(60+rank_B): {d.mean().item():+.4f}±{d.std().item()/len(d)**.5:.4f}", flush=True)
# hit rate of A-val liked targets by (A rank bucket, B rank bucket)
T = a.T
for lo, hi in ((1, 20), (21, 50), (51, 150)):
    m = (rA >= lo) & (rA <= hi)
    for blo, bhi in ((1, 50), (51, 300), (301, 10 ** 9)):
        mm = m & (rB >= blo) & (rB <= bhi)
        print(f"A rank {lo}-{hi}, B rank {blo}-{bhi}: share {mm.float().sum().item()/m.float().sum().item():.3f} P(liked) {(T[mm].mean().item() if mm.any() else float('nan')):.4f}", flush=True)
print("BLDONE", flush=True)
