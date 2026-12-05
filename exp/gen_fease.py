"""Future-EASE: closed-form linear map from history (up to a cut) to liked items in the next 25%.
B = (X^T X + lam I)^-1 X^T Y over rows (user, cut). Saves cache/fease_{tag}_{w}.npy and cache/full_fease_{tag}.npy."""
import os, sys, time
import numpy as np, pandas as pd, torch
from rs.common import load, Bench
dev = os.environ.get("DEV", "cuda:0")
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3)); U = b.users
WINS = sys.argv[1].split(",")
VARS = [dict(lam=300, mix=0.5), dict(lam=1000, mix=0.5), dict(lam=3000, mix=0.5), dict(lam=1000, mix=0.0), dict(lam=1000, mix=0.8)]
def get_fit(w):
    if w == "full": return tr
    if w in ("A", "B"): return b.windows[w][0]
    return pd.read_pickle(f"cache/stk_fit_{w}.pkl")
def inputs(items, pos, rat, cut, mix, low_w=0.5):
    seen = pos < cut
    base = np.where(rat >= 4, 1.0, low_w)
    rec = np.exp(-(cut - 1 - pos) / max(3.0, 0.15 * cut))
    return items[seen], (base * ((1 - mix) + mix * rec))[seen]
def build(fit, mix, cuts=np.arange(0.3, 0.81, 0.1), hor=0.25):
    rows_x, rows_y = [], []
    for u, g in fit.sort_values("time_idx").groupby("userId"):
        it, rt = g.movieId.to_numpy(), g.rating.to_numpy(); n = len(it); pos = np.arange(n)
        if n < 8: continue
        for c in cuts:
            cut = max(4, int(np.floor(c * n))); end = max(cut + 2, int(np.ceil(cut * (1 + hor))))
            xi, xv = inputs(it, pos, rt, cut, mix)
            ym = (pos >= cut) & (pos < end) & (rt >= 4)
            if ym.sum() == 0: continue
            rows_x.append((xi, xv)); rows_y.append(it[ym])
    R = len(rows_x)
    X = torch.zeros(R, ni, device=dev); Y = torch.zeros(R, ni, device=dev)
    for r, ((xi, xv), yi) in enumerate(zip(rows_x, rows_y)):
        X[r, torch.as_tensor(xi, device=dev)] = torch.as_tensor(xv, dtype=torch.float32, device=dev)
        Y[r, torch.as_tensor(yi, device=dev)] = 1.0
    return X, Y
def user_inputs(fit, mix):
    X = torch.zeros(len(U), ni, device=dev); row = {u: k for k, u in enumerate(U)}
    for u, g in fit[fit.userId.isin(row)].sort_values("time_idx").groupby("userId"):
        it, rt = g.movieId.to_numpy(), g.rating.to_numpy(); n = len(it)
        xi, xv = inputs(it, np.arange(n), rt, n, mix)
        X[row[u], torch.as_tensor(xi, device=dev)] = torch.as_tensor(xv, dtype=torch.float32, device=dev)
    return X
for w in WINS:
    fit = get_fit(w); t = time.time()
    for mix in sorted({v["mix"] for v in VARS}):
        X, Y = build(fit, mix); XU = user_inputs(fit, mix)
        G = X.T @ X; XY = X.T @ Y
        for v in [v for v in VARS if v["mix"] == mix]:
            Bm = torch.linalg.solve(G + v["lam"] * torch.eye(ni, device=dev), XY)
            S = (XU @ Bm).cpu().numpy().astype(np.float32)
            tag = f"l{v['lam']}_m{v['mix']}"
            np.save(f"cache/full_fease_{tag}.npy" if w == "full" else f"cache/fease_{tag}_{w}.npy", S)
            del Bm
        del X, Y, G, XY; torch.cuda.empty_cache()
    print(w, "rows done", round(time.time() - t), "s", flush=True)
print("done", flush=True)
