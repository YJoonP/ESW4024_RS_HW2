"""SLIM as extra member / ea replacement on A-like (A..A4), B and C windows; base = ensemble + length rule."""
from ev8 import *
AW = ["A", "A2", "A3", "A4"]; OTH = ["B"] + CW; WS = AW + OTH
D = load_all(WS)
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None] for w in WS}
INV = {w: {m: 1 / (60 + D[w].rank(AB[m])) for m in MODELS} for w in WS}
TASTE = ("va", "gc", "ea")
def lenf(w, m, a):
    f = torch.full_like(N[w], a)
    if m in TASTE: f = torch.where(N[w] < 20, f * .5, f); f = torch.where(N[w] >= 200, f * 1.5, f)
    return f
def ens(w, extra=None, wx=0.0, slot=None, taste_rule=False):
    s = 0
    for m in MODELS:
        inv = INV[w][m] if (slot != m or extra is None) else 1 / (60 + D[w].rank(extra))
        s = s + lenf(w, m, W0[m]) * inv
    if extra is not None and slot is None:
        f = lenf(w, "ea", wx) if taste_rule else wx
        s = s + f / (60 + D[w].rank(extra))
    return s
ref = {w: D[w].nd(ens(w)) for w in WS}
def pooled(f, ws):
    d = torch.cat([(f(D[w]) - ref[w])[~torch.isnan(ref[w])] for w in ws]); return d.mean().item(), d.std().item() / len(d) ** .5
def show(tag, f):
    a, ae = pooled(f, AW); o, oe = pooled(f, OTH)
    per = " ".join(f"{w}:{(torch.nanmean(f(D[w])) - torch.nanmean(ref[w])).item()*1e3:+.1f}" for w in WS)
    print(f"{tag:30s} A-like {a:+.4f}±{ae:.4f} | B+C {o:+.4f}±{oe:.4f} | per-window x1e-3 {per}", flush=True)
for l in (5, 10, 20):
    nm = f"slim_l{l}"
    print(f"{nm} alone:", " ".join(f"{w}:{torch.nanmean(D[w].nd(D[w].score_raw(nm))).item():.4f}" for w in ("A", "A2", "A3", "A4", "B")), flush=True)
    for wx in (0.25, 0.5, 0.75):
        show(f"+{nm} w{wx}", lambda d, nm=nm, wx=wx: d.nd(ens(d.w, nm, wx)))
        show(f"+{nm} w{wx} (taste rule)", lambda d, nm=nm, wx=wx: d.nd(ens(d.w, nm, wx, taste_rule=True)))
    show(f"{nm} replaces ea", lambda d, nm=nm: d.nd(ens(d.w, nm, slot="ea")))
