"""Per-user agreement-weighted RRF (label-free). va slot = bag."""
import sys, torch, numpy as np
sys.path.insert(0, "/home/youngjoon/recommendation/exp")
from ev8 import *
ws = WIN; D = load_all(ws)
def z(d, name):
    s = d.score_raw(name).masked_fill(d.excl, float("nan"))
    mu = torch.nanmean(s, 1, keepdim=True); sd = torch.sqrt(torch.nanmean((s - mu) ** 2, 1, keepdim=True))
    return torch.nan_to_num((s - mu) / (sd + 1e-9), nan=-1e9)
BAG = dict(va="vae_vae+vae10+recvae")
R = {}
for w in ws:
    d = D[w]; R[w] = torch.stack([to_rank(sum(z(d, n) for n in BAG[m].split("+")) / 3, d.excl) if m in BAG else d.rank(AB[m]) for m in MODELS]); d.R = {}
w0 = torch.tensor([W0[m] for m in MODELS], device=DEV)
def fuse(w, wu):  # wu: (M, U) weights
    return (wu[:, :, None] / (60 + R[w])).sum(0)
ref = {w: D[w].nd(fuse(w, w0[:, None].expand(7, len(U)))) for w in ws}
print("bagged W0", summ(D, lambda d: ref[d.w], ws=ws)[1], flush=True)
for N in (20, 50, 100):
    for g in (0.5, 1.0, 2.0):
        def f(d, N=N, g=g):
            w = d.w; base = fuse(w, w0[:, None].expand(7, len(U)))
            top = base.masked_fill(d.excl, -float("inf")).topk(N, 1).indices          # consensus top-N
            agree = torch.stack([(R[w][j].gather(1, top) <= N).float().mean(1) for j in range(7)])  # (M,U)
            wu = w0[:, None] * (agree / agree.mean(0, keepdim=True).clamp(min=1e-6)) ** g
            return d.nd(fuse(w, wu))
        print(f"agree N{N} g{g}", summ(D, f, ref, ws=ws)[1], flush=True)
# leave-one-out agreement (member vs consensus of others)
for g in (0.5, 1.0):
    def f(d, g=g, N=50):
        w = d.w; ag = []
        for j in range(7):
            m = w0.clone(); m[j] = 0; base = fuse(w, m[:, None].expand(7, len(U)))
            top = base.masked_fill(d.excl, -float("inf")).topk(N, 1).indices
            ag.append((R[w][j].gather(1, top) <= N).float().mean(1))
        ag = torch.stack(ag); wu = w0[:, None] * (ag / ag.mean(0, keepdim=True).clamp(min=1e-6)) ** g
        return d.nd(fuse(w, wu))
    print(f"agree-LOO N50 g{g}", summ(D, f, ref, ws=ws)[1], flush=True)
