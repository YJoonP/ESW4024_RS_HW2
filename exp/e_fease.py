"""Future-EASE: alone and as an extra member on top of ensemble + length rule."""
from ev8 import *
AW = ["A", "A2", "A3", "A4"]; WS = AW + WIN[1:]
D = load_all(WS)
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None] for w in WS}
INV = {w: {m: 1 / (60 + D[w].rank(AB[m])) for m in MODELS} for w in WS}
TASTE = ("va", "gc", "ea")
def base(w, extra=None, wx=0.0, drop=None):
    s = 0
    for m in MODELS:
        if m == drop: continue
        f = torch.full_like(N[w], W0[m])
        if m in TASTE: f = torch.where(N[w] < 20, f * .5, f); f = torch.where(N[w] >= 200, f * 1.5, f)
        s = s + f * INV[w][m]
    if extra: s = s + wx / (60 + D[w].rank(extra))
    return s
ref = {w: D[w].nd(base(w)) for w in WS}
TAGS = ["l300_m0.5", "l1000_m0.5", "l3000_m0.5", "l1000_m0.0", "l1000_m0.8"]
def show(tag, f):
    o, s = summ(D, f, ref, ws=WS)
    aw = torch.cat([(f(D[w]) - ref[w])[~torch.isnan(ref[w])] for w in AW])
    print(f"{tag:34s} A-like {aw.mean().item():+.4f}±{aw.std().item()/len(aw)**.5:.4f} | {s}", flush=True)
print("ref (ensemble + length rule):", " ".join(f"{w}:{torch.nanmean(ref[w]).item():.4f}" for w in WS))
for t in TAGS:
    nm = f"fease_{t}"
    print(f"{nm} alone:", " ".join(f"{w}:{torch.nanmean(D[w].nd(D[w].score_raw(nm))).item():.4f}" for w in ("A", "A2", "B", "C1")), flush=True)
for t in TAGS:
    nm = f"fease_{t}"
    for wx in (0.5, 1.0):
        show(f"+{nm} w{wx}", lambda d, nm=nm, wx=wx: d.nd(base(d.w, nm, wx)))
best = "fease_l1000_m0.5"
for dm in ("fa", "sl"):
    show(f"+{best} w1 drop {dm}", lambda d, dm=dm: d.nd(base(d.w, best, 1.0, drop=dm)))
