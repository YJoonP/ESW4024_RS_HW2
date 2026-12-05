"""Bag neural members of A-like windows to 3 seeds (seed 0 = existing stk_{m}_{w}; adds seeds 1, 2).
Saves cache/stk3_{m}_{w}.npy = mean of per-seed z-scores (seen = -1e9). argv: windows(comma)."""
import os, sys, time
import numpy as np, pandas as pd, torch
from rs.common import load, Bench, seen_mask
dev = os.environ.get("DEV", "cuda:0")
tr, te, nu, ni = load(); b = Bench(tr, te, ni, frac_range=(0.1, 0.3)); U = b.users
from rs.neural import SASRec
from rs.vae import MultVAE
from rs.gcn import LightGCN
from rs.extra import FutureAE
F = {"fa": lambda s: FutureAE(nu, ni, device=dev, seed=s),
     "va": lambda s: MultVAE(nu, ni, device=dev, seed=s),
     "gc": lambda s: LightGCN(nu, ni, device=dev, epochs=600, loss="ssm", n_neg=256, seed=s),
     "sa": lambda s: SASRec(nu, ni, device=dev, epochs=1100, lr=0.003, dropout=0.3, horizon=5, use_rating=True, target_min_rating=4.0, seed=s)}
def z(s, excl):
    s = np.where(excl, np.nan, s.astype(np.float64))
    return (s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9)
for w in sys.argv[1].split(","):
    fit = pd.read_pickle(f"cache/stk_fit_{w}.pkl"); excl = seen_mask(fit, U, ni)
    for m, f in F.items():
        t = time.time()
        zs = [z(np.load(f"cache/stk_{m}_{w}.npy"), excl)]
        for s in (1, 2):
            zs.append(z(f(s).fit(fit).score(U), excl)); torch.cuda.empty_cache()
        np.save(f"cache/stk3_{m}_{w}.npy", np.nan_to_num(np.mean(zs, 0), nan=-1e9).astype(np.float32))
        print(w, m, round(time.time() - t), "s", flush=True)
print("done", flush=True)
