"""Which relevance definition makes val track public best? (past submitted configs)"""
import sys
exec(open("exp/exp6.py").read().split("prev = None")[0])
REL = {"thr4": lambda r: (r >= 4).astype(np.float32), "thr3.5": lambda r: (r >= 3.5).astype(np.float32),
       "thr3": lambda r: (r >= 3).astype(np.float32), "all": lambda r: np.ones_like(r),
       "gain=r": lambda r: r.astype(np.float32), "gain=2^r-1": lambda r: (2 ** r - 1).astype(np.float32),
       "thr4 gain=r-3": lambda r: np.where(r >= 4, r - 3, 0).astype(np.float32), "thr4.5": lambda r: (r >= 4.5).astype(np.float32)}
ws = ["A", "B"] + CW
G = {}
for w in ws:
    d = D[w]; v = d.val; row = {u: k for k, u in enumerate(U)}
    v = v[v.userId.isin(row)]
    rr, cc, rt = v.userId.map(row).to_numpy(), v.movieId.to_numpy(), v.rating.to_numpy()
    for rn, f in REL.items():
        g = torch.zeros(len(U), ni, device=DEV); g[rr, cc] = torch.tensor(np.asarray(f(rt), dtype=np.float32), device=DEV)
        idcg = (g.topk(20, 1).values * disc).sum(1); G[w, rn] = (g, torch.where(idcg > 0, idcg, torch.full_like(idcg, float("nan"))))
def ndg(d, s, rn):
    g, idcg = G[d.w, rn]; top = s.masked_fill(d.excl, -float("inf")).topk(20, 1).indices
    return torch.nanmean((g.gather(1, top) * disc).sum(1) / idcg).item()
pubs = np.array([c[3] for c in CF])
for rn in REL:
    V = np.array([[ndg(D[w], D[w].rrf(wts, names), rn) for w in ws] for _, wts, names, _ in CF])
    for lab, val in (("A", V[:, 0]), ("B", V[:, 1]), ("C", V[:, 2:].mean(1)), ("all", V.mean(1))):
        s = (pubs @ val) / (val @ val); err = pubs - s * val
        r = np.corrcoef(pubs, val)[0, 1]; rs = np.corrcoef(pubs[:5], val[:5])[0, 1]
        print(f"{rn:14s} {lab:3s} scale {s:.3f} rmse {np.sqrt((err**2).mean()):.5f} corr6 {r:.3f} corr5(no probe) {rs:.3f} | vals " + " ".join(f"{x:.4f}" for x in val), flush=True)
