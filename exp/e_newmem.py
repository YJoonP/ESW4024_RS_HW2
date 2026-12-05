"""Screen new members: alone score, and as added member / replacing a slot, on top of ensemble + length rule.
argv: names(comma) windows(comma) [slot_to_replace_or_none]"""
import sys
from ev8 import *
names, WS = sys.argv[1].split(","), sys.argv[2].split(",")
D = load_all(WS)
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None] for w in WS}
INV = {w: {m: 1 / (60 + D[w].rank(AB[m])) for m in MODELS} for w in WS}
TASTE = ("va", "gc", "ea")
def lenf(w, m, a):
    f = torch.full_like(N[w], a)
    if m in TASTE: f = torch.where(N[w] < 20, f * .5, f); f = torch.where(N[w] >= 200, f * 1.5, f)
    return f
def ens(w, extra=None, wx=0.0, slot=None):
    s = 0
    for m in MODELS:
        inv = INV[w][m] if (slot != m or extra is None) else 1 / (60 + D[w].rank(extra))
        s = s + lenf(w, m, W0[m]) * inv
    if extra is not None and slot is None:
        s = s + wx / (60 + D[w].rank(extra))
    return s
ref = {w: D[w].nd(ens(w)) for w in WS}
print("ref:", " ".join(f"{w}:{torch.nanmean(ref[w]).item():.4f}" for w in WS), flush=True)
for nm in names:
    print(f"{nm} alone:", " ".join(f"{w}:{torch.nanmean(D[w].nd(D[w].score_raw(nm))).item():.4f}" for w in WS),
          "| sa alone:", " ".join(f"{w}:{torch.nanmean(D[w].nd(-D[w].rank(AB['sa']))).item():.4f}" for w in WS), flush=True)
    for wx in (0.25, 0.5, 1.0):
        print(f"  +{nm} w{wx}:", summ(D, lambda d: d.nd(ens(d.w, nm, wx)), ref, ws=WS)[1], flush=True)
    for sl in [x for x in sys.argv[3:]]:
        print(f"  {nm} replaces {sl}:", summ(D, lambda d: d.nd(ens(d.w, nm, slot=sl)), ref, ws=WS)[1], flush=True)
