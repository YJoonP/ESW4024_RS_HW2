"""EASE-neg with recency-weighted user input (B unchanged). Replace the ea slot and compare."""
import ev8
from ev8 import *
D = load_all()
def ease_B(fit):
    u, i, r = fit.userId.to_numpy(), fit.movieId.to_numpy(), fit.rating.to_numpy()
    L = torch.zeros(nu, ni, device=DEV, dtype=torch.float64); L[u[r >= 4], i[r >= 4]] = 1
    G = L.T @ L; G += 100 * torch.eye(ni, device=DEV, dtype=torch.float64); P = torch.linalg.inv(G); B = P / (-torch.diag(P)); B.fill_diagonal_(0)
    return B.float()
def user_input(fit, rho, mix):
    f = fit[fit.userId.isin(set(U))]
    row = {x: k for k, x in enumerate(U)}
    n = f.groupby("userId").time_idx.transform("max").to_numpy() + 1
    age = n - 1 - f.time_idx.to_numpy(); r = f.rating.to_numpy()
    base = np.where(r >= 4, 1.0, np.where(r <= 2.5, -1.0, 0.0))
    rec = np.exp(-age / np.maximum(3.0, rho * n)) if rho else np.ones_like(age, dtype=float)
    w = base * (mix + (1 - mix) * rec) if rho else base
    X = torch.zeros(len(U), ni, device=DEV); X[torch.tensor(f.userId.map(row).to_numpy(), device=DEV), torch.tensor(f.movieId.to_numpy(), device=DEV)] = torch.tensor(w, dtype=torch.float32, device=DEV)
    return X
VAR = [(0, 0)] + [(rho, mix) for rho in (0.1, 0.25, 0.5, 1.0) for mix in (0.0, 0.5)]
S = {}
for w in WIN:
    B = ease_B(D[w].fit)
    for rho, mix in VAR:
        S[w, rho, mix] = user_input(D[w].fit, rho, mix) @ B
    del B; torch.cuda.empty_cache(); print("done", w, flush=True)
ref = {w: D[w].nd(D[w].rrf()) for w in WIN}
for rho, mix in VAR:
    def f(d, rho=rho, mix=mix):
        R = to_rank(S[d.w, rho, mix], d.excl)
        s = sum(a / (60 + (R if m == "ea" else d.rank(AB[m]))) for m, a in W0.items())
        return d.nd(s)
    alone = lambda d, rho=rho, mix=mix: d.nd(S[d.w, rho, mix])
    print(f"rho{rho} mix{mix} alone:", " ".join(f"{w}:{torch.nanmean(alone(D[w])).item():.4f}" for w in ("A", "B")), "| as ea:", summ(D, f, ref)[1], flush=True)
