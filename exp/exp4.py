"""Leave-one-window-out weight tuning. Slot overrides via argv: 'va=vae_vae+vae10+recvae;gc=...'"""
import sys, torch, numpy as np
sys.path.insert(0, "/home/youngjoon/recommendation/exp")
from ev8 import *
ws = WIN
over = dict(kv.split("=") for kv in sys.argv[1].split(";")) if len(sys.argv) > 1 and sys.argv[1] else {}
D = load_all(ws)
def z(d, name):
    s = d.score_raw(name).masked_fill(d.excl, float("nan"))
    mu = torch.nanmean(s, 1, keepdim=True); sd = torch.sqrt(torch.nanmean((s - mu) ** 2, 1, keepdim=True))
    return torch.nan_to_num((s - mu) / (sd + 1e-9), nan=-1e9)
R = {}
for w in ws:
    d = D[w]; R[w] = []
    for m in MODELS:
        if m in over: R[w].append(to_rank(sum(z(d, n) for n in over[m].split("+")) / len(over[m].split("+")), d.excl))
        else: R[w].append(d.rank(AB[m]))
    d.R = {}
def nd(w, wts):
    d = D[w]; s = sum(a / (60 + R[w][j]) for j, a in enumerate(wts) if a); return d.nd(s)
def obj(wts, tw): return float(np.mean([torch.nanmean(nd(w, wts)).item() for w in tw]))
GRID = (0, .25, .5, .75, 1, 1.5, 2)
def tune(tw):
    cur = [1, 1, .5, .5, .5, 1, .5]; best = obj(cur, tw)
    for rnd in range(2):
        for j in range(7):
            for a in GRID:
                t = list(cur); t[j] = a; o = obj(t, tw)
                if o > best + 1e-5: best, cur = o, t
    return cur
w0 = [1, 1, .5, .5, .5, 1, .5]
base = {w: nd(w, w0) for w in ws}
print("slots", over, "| W0 per window", " ".join(f"{w}:{torch.nanmean(base[w]).item():.4f}" for w in ws), flush=True)
diffs = []
for h in ws:
    cur = tune([w for w in ws if w != h]); v = nd(h, cur); dd = v - base[h]; dd = dd[~torch.isnan(dd)]; diffs.append(dd)
    print(f"held-out {h}: tuned {dict(zip(MODELS, cur))} -> {torch.nanmean(v).item():.4f} ({dd.mean().item():+.4f}±{dd.std().item()/len(dd)**.5:.4f})", flush=True)
dd = torch.cat(diffs); print(f"LOWO pooled vs W0(original slots): {dd.mean().item():+.4f}±{dd.std().item()/len(dd)**.5:.4f}", flush=True)
for h in ws: pass
cur = tune(ws); print("all-8 tuned", dict(zip(MODELS, cur)), "mean", round(obj(cur, ws), 4), "| W0 with these slots", round(obj(w0, ws), 4), flush=True)
