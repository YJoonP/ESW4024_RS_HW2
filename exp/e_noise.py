"""How noisy is public for a given change? Per-user diff SD on A, implied SE for public subsets; also bootstrap of random half-subsets."""
import sys
sys.argv = [sys.argv[0]]
exec(open("exp/e_bucketw.py").read().split("V = {")[0])
TASTE = ("va", "gc", "ea")
LR = [(0, 20, m, .5) for m in TASTE] + [(200, 1e9, m, 1.5) for m in TASTE]
W00 = dict(W0)
def run(base, rules):
    W0.clear(); W0.update(W00); W0.update(base)
    out = {w: D[w].nd(rrf_u(D[w], rules)) for w in ("A", "B")}
    W0.clear(); W0.update(W00); return out
CASES = {"length rule": ({}, LR), "sk x0.5 +len": (dict(sk=.25), LR), "sk x1.5 +len": (dict(sk=.75), LR), "sk x2 +len": (dict(sk=1.0), LR)}
g = torch.Generator(device="cpu").manual_seed(0)
for k, (b, r) in CASES.items():
    o = run(b, r)
    for w in ("A", "B"):
        d = (o[w] - ref[w]); d = d[~torch.isnan(d)].cpu()
        sd = d.std().item(); n = len(d)
        half = torch.stack([d[torch.randperm(n, generator=g)[: n // 2]].mean() for _ in range(2000)])
        print(f"{k:14s} {w}: mean {d.mean().item():+.4f} | per-user SD {sd:.4f} | changed users {(d != 0).float().mean().item():.2f} | SE if 50% subset {sd/np.sqrt(n/2):.4f}, 30% {sd/np.sqrt(n*.3):.4f} | random-half spread (5-95%) {half.quantile(.05).item():+.4f} {half.quantile(.95).item():+.4f}", flush=True)
