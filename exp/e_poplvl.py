from ev8 import *
D = load_all()
def prep(d, m):
    fit = d.fit
    pop = np.bincount(fit.movieId, minlength=ni).astype(np.float32); lp = np.log1p(pop)
    last = fit.sort_values("time_idx").groupby("userId").tail(m).groupby("userId").movieId.apply(lambda s: lp[s.to_numpy()].mean())
    lvl = np.array([last.get(u, lp.mean()) for u in U], dtype=np.float32)
    return torch.tensor(lp, device=DEV)[None, :], torch.tensor(lvl, device=DEV)[:, None]
base = {w: D[w].rrf() for w in WIN}
ref = {w: D[w].nd(base[w]) for w in WIN}
print(summ(D, lambda d: d.nd(base[d.w]), None)[1], flush=True)
for m in (10, 20):
    P = {w: prep(D[w], m) for w in WIN}
    for sig in (0.75, 1.0, 1.5, 2.0, 3.0):
        for dl in (-0.5, 0.0, 0.5):
            f = lambda d: d.nd(base[d.w] * torch.exp(-0.5 * ((P[d.w][0] - P[d.w][1] - dl) / sig) ** 2))
            print(f"mult m{m} sig{sig} d{dl}", summ(D, f, ref)[1], flush=True)
