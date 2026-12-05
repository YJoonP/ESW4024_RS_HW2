"""DLAE / EDLAE (Steck 2020) on liked Gram, negative (<=2.5) inputs at scoring like m_ease_neg. Saves cache/{name}_{w}.npy for A,B (+C if argv)."""
import os, sys, numpy as np, pandas as pd, torch
from rs.common import load, Bench
tr, te, nu, ni = load(); b = Bench(tr, te, ni, frac_range=(0.1, 0.3)); dev = os.environ.get("DEV", "cuda:1")
wins = sys.argv[1].split(",")
CFG = [(kind, lam, p, neg) for kind in ("dlae", "edlae") for lam in (30, 100, 300) for p in (0.25, 0.5) for neg in (1.0,)]
for w in wins:
    fit = b.windows[w][0] if w in ("A", "B") else pd.read_pickle(f"cache/stk_fit_{w}.pkl")
    u, i, r = fit.userId.to_numpy(), fit.movieId.to_numpy(), fit.rating.to_numpy()
    L = torch.zeros(nu, ni, device=dev, dtype=torch.float64); L[u[r >= 4], i[r >= 4]] = 1
    G = L.T @ L; dg = torch.diag(G).clone()
    X = L.clone(); X[u[r <= 2.5], i[r <= 2.5]] = -1.0; Xq = X[b.users]
    for kind, lam, p, neg in CFG:
        Lam = lam + p / (1 - p) * dg
        P = torch.linalg.inv(G + torch.diag(Lam))
        if kind == "dlae":
            B = torch.eye(ni, device=dev, dtype=torch.float64) - P * Lam[None, :]     # (G+Λ)^-1 G = I - P Λ
        else:
            B = (torch.eye(ni, device=dev, dtype=torch.float64) - P / torch.diag(P)[None, :]).fill_diagonal_(0)   # EASE form with Λ = λI + p/(1-p) diag(G)
        name = f"{kind}_l{lam}_p{p}"
        np.save(f"cache/{name}_{w}.npy", (Xq @ B).float().cpu().numpy()); print(w, name, flush=True)
