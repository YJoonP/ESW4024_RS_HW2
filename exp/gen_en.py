import os, numpy as np, pandas as pd, torch
from rs.common import load, Bench
tr, te, nu, ni = load(); b = Bench(tr, te, ni, frac_range=(0.1, 0.3)); dev = os.environ.get("DEV", "cuda:1")
def ease_neg(fit):
    u, i, r = fit.userId.to_numpy(), fit.movieId.to_numpy(), fit.rating.to_numpy()
    L = torch.zeros(nu, ni, device=dev, dtype=torch.float64); L[u[r >= 4], i[r >= 4]] = 1
    G = L.T @ L; G += 100 * torch.eye(ni, device=dev, dtype=torch.float64); P = torch.linalg.inv(G); B = P / (-torch.diag(P)); B.fill_diagonal_(0)
    L[u[r <= 2.5], i[r <= 2.5]] = -1.0
    return (L[b.users] @ B).cpu().numpy()
for k in range(1, 7):
    fit = pd.read_pickle(f"cache/stk_fit_C{k}.pkl"); np.save(f"cache/stk_en_C{k}.npy", ease_neg(fit).astype(np.float32)); print("en", k, flush=True)
