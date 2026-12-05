from ev8 import *
from scipy.stats import spearmanr
D = load_all(["A"]); d = D["A"]; fit = d.fit
pop = np.bincount(fit.movieId, minlength=ni).astype(float); lp = np.log1p(pop)
# within-user trend of popularity along sequence
rs = []
for u, g in fit.sort_values("time_idx").groupby("userId"):
    if len(g) >= 20: rs.append(spearmanr(g.time_idx, lp[g.movieId]).correlation)
print("within-user spearman(time, logpop): median %.3f mean %.3f" % (np.nanmedian(rs), np.nanmean(rs)))
last = fit.sort_values("time_idx").groupby("userId").tail(10).groupby("userId").movieId.apply(lambda s: lp[s.to_numpy()].mean())
allm = fit.groupby("userId").movieId.apply(lambda s: lp[s.to_numpy()].mean())
T = d.T.cpu().numpy(); rec = d.rrf().masked_fill(d.excl, -float("inf")).topk(20, 1).indices.cpu().numpy()
lt, rl, al = [], [], []
for k, u in enumerate(U):
    t = np.flatnonzero(T[k])
    if len(t): lt.append(lp[t].mean() - last[u]); al.append(lp[t].mean() - allm[u]); rl.append(lp[rec[k]].mean() - last[u])
print("target logpop minus last10 logpop: mean %.3f | minus all-history mean %.3f | our recs minus last10 %.3f" % (np.mean(lt), np.mean(al), np.mean(rl)))
print("corr over users: target logpop vs last10 %.3f, vs all-history %.3f" % (np.corrcoef([lp[np.flatnonzero(T[k])].mean() for k in range(len(U)) if T[k].any()], [last[u] for k,u in enumerate(U) if T[k].any()])[0,1], np.corrcoef([lp[np.flatnonzero(T[k])].mean() for k in range(len(U)) if T[k].any()], [allm[u] for k,u in enumerate(U) if T[k].any()])[0,1]))
