"""Extra A-like windows: hold out the last 10-30% of each test user's full train (like A, different seed).
argv: window_name seed. Members as in stack_gen (single seed), ea = EASE-neg. Saves cache/stk_{m}_{w}.npy, stk_en_{w}.npy, stk_fit/val pickles."""
import os, sys, time
import numpy as np, pandas as pd, torch
from rs.common import load, Bench, split
w, seed = sys.argv[1], int(sys.argv[2]); dev = os.environ.get("DEV", "cuda:0")
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3)); U = b.users
fit, val = split(tr, U, mode="last", seed=seed, frac_range=(0.1, 0.3))
fit.to_pickle(f"cache/stk_fit_{w}.pkl"); val.to_pickle(f"cache/stk_val_{w}.pkl")
from rs.models import SLIST
from rs.neural import SASRec
from rs.vae import MultVAE
from rs.gcn import LightGCN
from rs.extra import FutureAE, SeqKNN
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
F = {"sl": lambda: SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11, low_w=0.5, device=dev),
     "sk": lambda: SeqKNN(nu, ni, device=dev),
     "fa": lambda: FutureAE(nu, ni, device=dev),
     "va": lambda: MultVAE(nu, ni, device=dev),
     "gc": lambda: LightGCN(nu, ni, device=dev, epochs=600, loss="ssm", n_neg=256),
     "sa": lambda: SASRec(nu, ni, device=dev, epochs=1100, lr=0.003, dropout=0.3, horizon=5, use_rating=True, target_min_rating=4.0)}
def ease_neg(fit):
    u, i, r = fit.userId.to_numpy(), fit.movieId.to_numpy(), fit.rating.to_numpy()
    L = torch.zeros(nu, ni, device=dev, dtype=torch.float64); L[u[r >= 4], i[r >= 4]] = 1
    G = L.T @ L; G += 100 * torch.eye(ni, device=dev, dtype=torch.float64); P = torch.linalg.inv(G); B = P / (-torch.diag(P)); B.fill_diagonal_(0)
    L[u[r <= 2.5], i[r <= 2.5]] = -1.0
    return (L[U] @ B).cpu().numpy()
t = time.time(); np.save(f"cache/stk_en_{w}.npy", ease_neg(fit).astype(np.float32)); print(w, "en", round(time.time() - t), "s", flush=True)
torch.cuda.empty_cache()
for m, f in F.items():
    t = time.time(); np.save(f"cache/stk_{m}_{w}.npy", f().fit(fit).score(U).astype(np.float32)); print(w, m, round(time.time() - t), "s", flush=True)
    torch.cuda.empty_cache()
print("done", w, flush=True)
