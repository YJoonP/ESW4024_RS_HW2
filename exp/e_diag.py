"""Bottleneck diagnosis on A-like windows (length-rule ensemble, STK3=1).
Where liked targets sit in the ranking, oracle NDCG@20 if top-K were perfectly reordered,
top-20 slot composition (liked / watched-not-liked / not watched), cold targets, user-length breakdown."""
import os
from ev8 import *
AW = os.environ.get("AWS", "A,A2,A3,A4,A5,A6").split(",")
D = load_all(AW)
TASTE = ("va", "gc", "ea")
KS = [20, 50, 100, 150, 300, 1000]
RB = [(1, 20), (21, 50), (51, 150), (151, 300), (301, 1000), (1001, 10 ** 9)]
LB = [(0, 20), (20, 50), (50, 200), (200, 10 ** 9)]
cd = torch.cat([torch.zeros(1, device=DEV), disc.cumsum(0)])
acc = {}
def add(k, v): acc.setdefault(k, []).append(float(v))
for w in AW:
    d = D[w]; fit, val = d.fit, d.val
    n = torch.tensor(fit.groupby("userId").size().reindex(U).fillna(0).to_numpy(), device=DEV, dtype=torch.float32)
    def lenf(m, a):
        f = torch.full_like(n, a)[:, None]
        if m in TASTE: f = torch.where(n[:, None] < 20, f * .5, f); f = torch.where(n[:, None] >= 200, f * 1.5, f)
        return f
    base = sum(lenf(m, W0[m]) / (60 + d.rank(AB[m])) for m in MODELS)
    R = to_rank(base, d.excl)
    T = d.T; ok = ~torch.isnan(d.idcg); nt = T.sum(1)
    g = val.groupby("userId").movieId.apply(list); TA = torch.zeros_like(T)
    for k, u in enumerate(U): TA[k, g.get(u, [])] = 1
    nd = d.nd(base); add("base", nd[ok].mean())
    # rank distribution of liked targets (micro) and per-user recall@K
    rr = R[T > 0]
    for lo, hi in RB: add(f"rank {lo}-{hi}", ((rr >= lo) & (rr <= hi)).float().mean())
    for K in KS:
        h = ((R <= K) & (T > 0)).sum(1)
        add(f"recall@{K}", (h[ok] / nt[ok]).mean())
        add(f"oracle@{K}", (cd[h.clamp(max=20)] / d.idcg)[ok].mean())
    # slot composition of top-20
    top = base.masked_fill(d.excl, -float("inf")).topk(20, 1).indices
    lk = T.gather(1, top); wa = TA.gather(1, top)
    add("slot liked", lk[ok].mean()); add("slot watched-not-liked", (wa - lk)[ok].mean()); add("slot not watched", (1 - wa)[ok].mean())
    add("val like rate (liked/watched)", (T.sum(1)[ok] / TA.sum(1)[ok]).mean())
    add("like rate among watched slots", (lk[ok].sum() / wa[ok].sum()))
    # NDCG if 'watched' counted as relevant (same ranking)
    na = TA.sum(1); idw = cd[na.clamp(max=20).long()]
    add("ndcg watched-as-relevant", ((wa * disc).sum(1)[ok] / idw[ok]).mean())
    # cold liked targets
    pop = torch.tensor(np.bincount(fit.movieId, minlength=ni), device=DEV, dtype=torch.float32)
    P = pop[None, :].expand_as(T)
    add("liked targets pop=0 (micro)", (P[T > 0] == 0).float().mean())
    add("liked targets pop<=2 (micro)", (P[T > 0] <= 2).float().mean())
    add("liked targets pop<=5 (micro)", (P[T > 0] <= 5).float().mean())
    # per-rank precision and random order within top-20
    for lo, hi in [(1, 1), (2, 5), (6, 10), (11, 20)]:
        add(f"P(liked) at rank {lo}-{hi}", lk[ok][:, lo - 1:hi].mean())
    h20 = lk.sum(1); add("top20 random order ndcg", (h20 * disc.mean() / d.idcg)[ok].mean())
    # recall@150 and top-20 share by item popularity in fit
    for lo, hi in [(0, 0), (1, 5), (6, 20), (21, 50), (51, 10 ** 9)]:
        pm = (P >= lo) & (P <= hi)
        tm = (T > 0) & pm
        add(f"pop[{lo},{hi}] share of liked targets", tm.sum() / (T > 0).sum())
        add(f"pop[{lo},{hi}] recall@150", ((R <= 150) & tm).sum() / tm.sum().clamp(min=1))
        add(f"pop[{lo},{hi}] share of top20 slots", pm.gather(1, top)[ok].float().mean())
    # user-length buckets
    h150 = ((R <= 150) & (T > 0)).sum(1); o150 = cd[h150.clamp(max=20)] / d.idcg
    gap_tot = (o150 - nd)[ok].sum()
    for lo, hi in LB:
        m = ok & (n >= lo) & (n < hi)
        add(f"len[{lo},{hi}) user share", m.float().sum() / ok.float().sum())
        add(f"len[{lo},{hi}) base", nd[m].mean()); add(f"len[{lo},{hi}) oracle@150", o150[m].mean())
        add(f"len[{lo},{hi}) recall@150", (h150[m] / nt[m]).mean()); add(f"len[{lo},{hi}) #liked targets", nt[m].mean())
        add(f"len[{lo},{hi}) share of oracle150 gap", (o150 - nd)[m].sum() / gap_tot)
    # by number of liked targets
    for lo, hi in [(1, 2), (2, 5), (5, 20), (20, 10 ** 9)]:
        m = ok & (nt >= lo) & (nt < hi)
        add(f"#liked[{lo},{hi}) user share", m.float().sum() / ok.float().sum()); add(f"#liked[{lo},{hi}) base", nd[m].mean())
    add("users without liked target (excluded)", (~ok).float().mean())
print("windows", AW)
for k, v in acc.items():
    a = np.array(v); print(f"{k:42s} mean {a.mean():.4f} | " + " ".join(f"{x:.4f}" for x in a), flush=True)
print("DIAGDONE", flush=True)
