"""Re-fit base RRF weights after swapping in the strong FutureAE (fa -> FA env). Coordinate search, leave-one-window-out check (fit on 5, eval on the 6th)."""
import os
os.environ.setdefault("STK3", "1")
from ev8 import *
AW = os.environ.get("AWS", "A,A2,A3,A4,A5,A6").split(",")
D = load_all(AW); TASTE = ("va", "gc", "ea"); FA = os.environ.get("FA", "fae_mc1_ep150_hz4")
EXTRA = [x for x in os.environ.get("EXTRA", "fae_mc05_ep150,sknn_lu1_lv40").split(",") if x]
NAMES = list(MODELS) + EXTRA
INV, OK, B0 = {}, {}, {}
for w in AW:
    d = D[w]; OK[w] = ~torch.isnan(d.idcg)
    n = torch.tensor(d.fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
    for m in NAMES:
        nm = FA if m == "fa" else AB.get(m, m)
        r = to_rank(np.load(f"cache/{nm}_{w}.npy"), d.excl) if (m == "fa" or m in EXTRA) else d.rank(nm)
        f = torch.ones_like(n)
        if m in TASTE: f = torch.where(n < 20, f * .5, f); f = torch.where(n >= 200, f * 1.5, f)
        INV[(w, m)] = f / (60 + r)
    def lf(m):
        f = torch.ones_like(n)
        if m in TASTE: f = torch.where(n < 20, f * .5, f); f = torch.where(n >= 200, f * 1.5, f)
        return f
    B0[w] = d.nd(sum(W0[m] * lf(m) / (60 + d.rank(AB[m])) for m in MODELS))  # original base (old fa)
def score(wts, ws):
    out = []
    for w in ws:
        v = D[w].nd(sum(a * INV[(w, m)] for m, a in wts.items() if a)); out.append((v - B0[w])[OK[w]])
    return torch.cat(out)
GRID = (0, .25, .5, .75, 1, 1.5, 2, 3)
def search(ws):
    wts = dict(W0); wts["fa"] = 2.0
    for m in EXTRA: wts[m] = 0.0
    best = score(wts, ws).mean().item()
    for _ in range(3):
        for m in NAMES:
            for g in GRID:
                t = dict(wts); t[m] = g; s = score(t, ws).mean().item()
                if s > best + 1e-5: best, wts = s, t
    return wts, best
start = dict(W0); start["fa"] = 2.0
s0 = score(start, AW); print(f"start (fa->{FA} w2): {s0.mean().item():+.4f}±{s0.std().item()/len(s0)**.5:.4f}", flush=True)
wall, ball = search(AW); sa = score(wall, AW)
print("all-window fit:", {k: v for k, v in wall.items()}, f"{sa.mean().item():+.4f}±{sa.std().item()/len(sa)**.5:.4f}", flush=True)
held = []
for hw in AW:
    wts, _ = search([x for x in AW if x != hw]); v = score(wts, [hw]); held.append(v)
    print(f"  LOWO hold {hw}: {v.mean().item()*1e3:+.1f}  weights " + " ".join(f"{k}:{a}" for k, a in wts.items()), flush=True)
hh = torch.cat(held); print(f"LOWO pooled: {hh.mean().item():+.4f}±{hh.std().item()/len(hh)**.5:.4f}", flush=True)
print("WSDONE", flush=True)
