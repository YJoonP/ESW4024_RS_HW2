"""Global item order from pairwise precedence (HodgeRank on within-user order, offsets 1..W), fit-only per window.
Q1: do users' sequences follow one global order (per-user Kendall-like agreement)?
Q2: does 'items just after the user's last items in that order' predict liked targets (alone, and added to the length-rule ensemble)?"""
import os
from ev8 import *
AW = os.environ.get("AWS", "A,A2,A3").split(",")
WIN_ = int(os.environ.get("HW", "10"))
D = load_all(AW)
TASTE = ("va", "gc", "ea")
def hodge(fit, W):
    d = fit.sort_values(["userId", "time_idx"]); I, J, V = [], [], []
    for _, s in d.groupby("userId").movieId:
        s = s.to_numpy()
        for k in range(1, W + 1):
            if len(s) > k: I.append(s[:-k]); J.append(s[k:]); V.append(np.full(len(s) - k, 1.0 / k))
    I = torch.tensor(np.concatenate(I), device=DEV); J = torch.tensor(np.concatenate(J), device=DEV); V = torch.tensor(np.concatenate(V), device=DEV, dtype=torch.float32)
    M = torch.zeros(ni, ni, device=DEV); M.index_put_((I, J), V, accumulate=True)
    A = M + M.T; F = M - M.T                      # F[i,j] > 0: i tends to come before j
    L = torch.diag(A.sum(1)) - A
    b = -F.sum(1)                                  # items that come first get low pi
    pi = torch.linalg.solve(L + 1e-3 * torch.eye(ni, device=DEV), b)
    deg = A.sum(1); del M, A, F, L; torch.cuda.empty_cache()
    return pi, deg
for w in AW:
    d = D[w]; fit = d.fit
    n = torch.tensor(fit.groupby("userId").size().reindex(U).fillna(0).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
    def lenf(m, a):
        f = torch.full_like(n, a)
        if m in TASTE: f = torch.where(n < 20, f * .5, f); f = torch.where(n >= 200, f * 1.5, f)
        return f
    base = sum(lenf(m, W0[m]) / (60 + d.rank(AB[m])) for m in MODELS); nb = d.nd(base); ok = ~torch.isnan(d.idcg)
    pi, deg = hodge(fit, WIN_)
    pin = pi.cpu().numpy(); dg = deg.cpu().numpy()
    # Q1: per-user agreement of adjacent pairs with global order
    srt = fit.sort_values(["userId", "time_idx"]); agree = []
    for _, s in srt.groupby("userId").movieId:
        s = s.to_numpy(); a, bb = pin[s[:-1]], pin[s[1:]]; agree.append(np.mean(bb > a))
    agree = np.array(agree)
    print(f"[{w}] adjacent pairs following global order: mean {agree.mean():.3f} | user quantiles {np.round(np.quantile(agree,[.1,.25,.5,.75,.9]),3)} | users >0.8: {np.mean(agree>0.8):.3f} >0.9: {np.mean(agree>0.9):.3f}", flush=True)
    # Q2: target position relative to the user's last items
    last = srt.groupby("userId").tail(1).set_index("userId").movieId.reindex(U).to_numpy()
    last5 = srt.groupby("userId").tail(5).groupby("userId").movieId.apply(lambda s: np.median(pin[s.to_numpy()])).reindex(U).to_numpy()
    tgt = d.val[d.val.rating >= 4]; um = {u: k for k, u in enumerate(U)}
    dl = pin[tgt.movieId.to_numpy()] - pin[last[tgt.userId.map(um).to_numpy()]]
    sdp = np.std(pin[dg > 0])
    print(f"[{w}] target pi - last pi (in std of pi): quantiles {np.round(np.quantile(dl / sdp, [.1, .25, .5, .75, .9]), 3)} | share > 0: {np.mean(dl > 0):.3f}", flush=True)
    P = pi[None, :]; PL = torch.tensor(pin[last], device=DEV)[:, None]; P5 = torch.tensor(last5, device=DEV, dtype=torch.float32)[:, None]
    lp = torch.log1p(torch.tensor(np.bincount(fit.movieId, minlength=ni), device=DEV, dtype=torch.float32))[None, :]
    var = {"-|pi-last|": -(P - PL).abs(), "-|pi-last5|": -(P - P5).abs(), "-|pi-last5| + .3 logpop": -(P - P5).abs() / sdp + .3 * lp,
           "after last5 near": torch.where(P > P5, -(P - P5), -1e3 + 0 * P)}
    for k, s in var.items():
        s = s.masked_fill(deg[None, :] == 0, -1e6)
        alone = d.nd(s)[ok].mean().item(); r = to_rank(s, d.excl)
        adds = {a: (d.nd(base + a / (60 + r)) - nb)[ok] for a in (0.25, 0.5, 1.0)}
        print(f"[{w}] {k:26s} alone {alone:.4f} | ens {nb[ok].mean().item():.4f} add " + " ".join(f"{a}:{v.mean().item():+.4f}±{v.std().item()/len(v)**.5:.4f}" for a, v in adds.items()), flush=True)
print("HDONE", flush=True)
