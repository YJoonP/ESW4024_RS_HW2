"""Do userIds carry time/ordering info? Jaccard similarity of item sets vs |userId difference| (shuffled baseline)."""
import numpy as np, torch, pandas as pd
from rs.common import load
tr, te, nu, ni = load(); DEV = "cuda:0"
M = torch.zeros(nu, ni, device=DEV); M[torch.tensor(tr.userId.values, device=DEV), torch.tensor(tr.movieId.values, device=DEV)] = 1
inter = M @ M.T; sz = M.sum(1); jac = inter / (sz[:, None] + sz[None, :] - inter)
iu = torch.triu_indices(nu, nu, 1, device=DEV); J = jac[iu[0], iu[1]]; dist = (iu[1] - iu[0]).float()
for lo, hi in ((1, 1), (2, 5), (6, 20), (21, 100), (101, 300), (301, 700)):
    m = (dist >= lo) & (dist <= hi); print(f"|uid diff| {lo}-{hi}: mean Jaccard {J[m].mean().item():.4f} (n={int(m.sum())})", flush=True)
perm = torch.randperm(nu, device=DEV); jp = jac[perm][:, perm]; Jp = jp[iu[0], iu[1]]
for lo, hi in ((1, 1), (2, 5), (301, 700)):
    m = (dist >= lo) & (dist <= hi); print(f"shuffled ids {lo}-{hi}: {Jp[m].mean().item():.4f}", flush=True)
# also: does userId correlate with the user's mean item popularity / history length?
pop = np.bincount(tr.movieId, minlength=ni); g = tr.groupby("userId")
mp = g.movieId.apply(lambda s: np.log1p(pop[s.values]).mean()); ln = g.size()
from scipy.stats import spearmanr
print("spearman(userId, mean log pop of items)", round(spearmanr(mp.index, mp.values)[0], 3), "| spearman(userId, #ratings)", round(spearmanr(ln.index, ln.values)[0], 3), flush=True)
