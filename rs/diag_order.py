import numpy as np, pandas as pd, scipy.sparse as sp
from rs.common import load
tr, te, nu, ni = load()
tr = tr.sort_values(["userId", "time_idx"])
seqs = [g.to_numpy() for _, g in tr.groupby("userId").movieId]
pop = np.bincount(tr.movieId, minlength=ni)
top = np.argsort(-pop)[:1500]; idx = -np.ones(ni, int); idx[top] = np.arange(len(top))
before = np.zeros((1500, 1500))
for s in seqs:
    m = idx[s]; m = m[m >= 0]
    if len(m) > 1:
        iu = np.triu_indices(len(m), 1)
        np.add.at(before, (m[iu[0]], m[iu[1]]), 1)
tot = before + before.T
mask = np.triu(tot >= 30, 1)
frac = before[mask] / tot[mask]
print("pairs with >=30 co-occurrences:", mask.sum())
print("P(i before j) quantiles:", np.quantile(frac, [.01, .05, .25, .5, .75, .95, .99]).round(3))
print("share of pairs with strong order (>0.8 or <0.2):", ((frac > .8) | (frac < .2)).mean().round(3), " (>0.9 or <0.1):", ((frac > .9) | (frac < .1)).mean().round(3))
# expected under random order: binomial spread
n = tot[mask]; print("binomial-expected share >0.8/<0.2:", np.mean([2 * (np.random.binomial(int(k), .5, 200) / k > .8).mean() for k in n[:3000]]).round(4))
# 1-D ordering score per item: mean of (P(i before others)) -> 'earliness'
with np.errstate(invalid="ignore", divide="ignore"):
    P = np.where(tot >= 10, before / tot, np.nan)
early = np.nanmean(P, 1)
print("item earliness score quantiles:", np.nanquantile(early, [.01, .1, .5, .9, .99]).round(3))
np.save("cache/early_top1500.npy", np.stack([top, early]))
# transitivity check: does earliness predict pair order?
e_i, e_j = np.broadcast_to(early[:, None], tot.shape)[mask], np.broadcast_to(early[None, :], tot.shape)[mask]
print("corr(earliness diff, P(i before j)):", np.corrcoef(e_i - e_j, frac)[0, 1].round(3))
# adjacency repeat: consecutive pair (a,b) appears as consecutive (either order) in another user
from collections import Counter
adj = Counter()
for s in seqs:
    for a, b in zip(s[:-1], s[1:]): adj[(min(a, b), max(a, b))] += 1
c = np.array(list(adj.values())); print("adjacent pairs:", len(c), "share of adjacent occurrences whose pair repeats in >=2 users:", (c[c >= 2].sum() / c.sum()).round(3), ">=5:", (c[c >= 5].sum() / c.sum()).round(3))
# same but chance level: shuffle each user's sequence
adj2 = Counter(); rng = np.random.default_rng(0)
for s in seqs:
    s = rng.permutation(s)
    for a, b in zip(s[:-1], s[1:]): adj2[(min(a, b), max(a, b))] += 1
c2 = np.array(list(adj2.values())); print("  shuffled baseline: >=2:", (c2[c2 >= 2].sum() / c2.sum()).round(3), ">=5:", (c2[c2 >= 5].sum() / c2.sum()).round(3))
