"""Era axis from SVD components: does target era follow the user's recent era, and does an era-proximity
popularity member help the ensemble (A, A2)?"""
from ev8 import *
WS = ["A", "A2"]
D = load_all(WS)
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None] for w in WS}
INV = {w: {m: 1 / (60 + D[w].rank(AB[m])) for m in MODELS} for w in WS}
TASTE = ("va", "gc", "ea")
def lenf(w, m, a):
    f = torch.full_like(N[w], a)
    if m in TASTE: f = torch.where(N[w] < 20, f * .5, f); f = torch.where(N[w] >= 200, f * 1.5, f)
    return f
base = {w: sum(lenf(w, m, W0[m]) * INV[w][m] for m in MODELS) for w in WS}
ref = {w: D[w].nd(base[w]) for w in WS}
def comps(fit, k=8):
    X = torch.zeros(nu, ni, device=DEV); X[torch.tensor(fit.userId.to_numpy(), device=DEV), torch.tensor(fit.movieId.to_numpy(), device=DEV)] = 1
    Xn = X / X.sum(1, keepdim=True).clamp(min=1).sqrt() / X.sum(0, keepdim=True).clamp(min=1).sqrt()
    Uu, S, V = torch.svd_lowrank(Xn, q=k + 2, niter=6)
    return V[:, :k]  # items x k
for w in WS:
    d = D[w]; fit = d.fit; V = comps(fit)
    pop = torch.tensor(np.bincount(fit.movieId[fit.rating >= 4], minlength=ni).astype(np.float32), device=DEV)
    srt = fit.sort_values("time_idx"); last = srt.groupby("userId").tail(10)
    row = {u: k for k, u in enumerate(U)}; last = last[last.userId.isin(row)]
    L = torch.zeros(len(U), ni, device=DEV); L[torch.tensor(last.userId.map(row).to_numpy(), device=DEV), torch.tensor(last.movieId.to_numpy(), device=DEV)] = 1
    for c in range(V.shape[1]):
        nu_i = V[:, c]; nu_i = (nu_i - nu_i[pop > 0].mean()) / nu_i[pop > 0].std()
        e_u = (L @ nu_i) / L.sum(1).clamp(min=1)
        t_e = (d.T @ nu_i) / d.T.sum(1).clamp(min=1); ok = d.T.sum(1) > 0
        top = base[w].masked_fill(d.excl, -float("inf")).topk(20, 1).indices; r_e = nu_i[top].mean(1)
        corr = torch.corrcoef(torch.stack([t_e[ok], e_u[ok]]))[0, 1].item()
        gap_t = (t_e - e_u)[ok].mean().item(); gap_r = (r_e - e_u)[ok].mean().item()
        line = f"{w} comp{c}: corr(target era, recent era) {corr:+.3f} | target-recent {gap_t:+.3f} | our top20-recent {gap_r:+.3f}"
        for sig in (0.5, 1.0):
            s = torch.log1p(pop)[None, :] - (nu_i[None, :] - e_u[:, None]) ** 2 / (2 * sig ** 2)
            R = to_rank(s, d.excl)
            for a in (0.25, 0.5):
                v = d.nd(base[w] + a / (60 + R)); dd = (v - ref[w])[~torch.isnan(ref[w])]
                line += f" | s{sig} w{a} {dd.mean().item()*1e3:+.1f}"
        print(line, flush=True)
