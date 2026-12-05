"""Extra seeds for a bagged member on one A-like window. argv: member window seeds(comma).
Saves per-seed z-scores (seen = nan -> -1e9) to cache/seed_{m}_{w}_s{seed}.npy."""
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
m, w, seeds = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
if w == "full": fit, UU = tr, te.userId.to_numpy()
elif w in ("A", "B"): fit, UU = b.windows[w][0], U
else: fit, UU = pd.read_pickle(f"cache/stk_fit_{w}.pkl"), U
excl = seen_mask(fit, UU, ni)
for s in seeds:
    t = time.time(); sc = F[m](s).fit(fit).score(UU).astype(np.float64); sc = np.where(excl, np.nan, sc)
    zz = (sc - np.nanmean(sc, 1, keepdims=True)) / (np.nanstd(sc, 1, keepdims=True) + 1e-9)
    np.save(f"cache/seed_{m}_{w}_s{s}.npy", np.nan_to_num(zz, nan=-1e9).astype(np.float32)); torch.cuda.empty_cache()
    print(m, w, "seed", s, round(time.time() - t), "s", flush=True)
print("done", m, w, flush=True)
