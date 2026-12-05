"""Which relevance definition makes public/A constant across probes? A-window NDCG@20 under thresholds, idcg=min(n,20)."""
import numpy as np, torch
from ev8 import *
d = W("A"); val = d.val
pub = {"fae3": 0.14669, "sasrec": 0.12875, "seqknn": 0.14388, "taste": 0.13363, "likedpop": 0.07960, "lenrule_ens": 0.17411}
fit = d.fit
lk = np.bincount(fit.movieId[fit.rating >= 4], minlength=ni).astype(np.float32)
S = {"fae3": -d.rank("fae3"), "sasrec": -d.rank("sas_rin_t4"), "seqknn": -d.rank("m_sknn_d"),
     "taste": sum(0.5 / (60 + d.rank(AB[m])) for m in ("va", "gc", "ea")),
     "likedpop": torch.tensor(lk, device=DEV)[None, :].expand(len(U), ni).clone()}
n = torch.tensor(fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
def lenf(m, a):
    f = torch.full_like(n, a)
    if m in ("va", "gc", "ea"): f = torch.where(n < 20, f * .5, f); f = torch.where(n >= 200, f * 1.5, f)
    return f
S["lenrule_ens"] = sum(lenf(m, W0[m]) / (60 + d.rank(AB[m])) for m in MODELS)
for thr in (0.5, 3.0, 3.5, 4.0, 4.5, 5.0):
    g = val[val.rating >= thr].groupby("userId").movieId.apply(list); T = torch.zeros(len(U), ni, device=DEV)
    for k, u in enumerate(U): T[k, g.get(u, [])] = 1
    nt = T.sum(1); idcg = torch.stack([disc[: int(min(x, 20))].sum() if x else torch.tensor(float("nan"), device=DEV) for x in nt.tolist()]); ok = ~torch.isnan(idcg)
    for gain in ("bin", "rating"):
        if gain == "rating":
            R = torch.zeros(len(U), ni, device=DEV); vv = val[val.rating >= thr]; um = {u: k for k, u in enumerate(U)}; vv = vv[vv.userId.isin(um)]
            R[torch.tensor(vv.userId.map(um).to_numpy(), device=DEV), torch.tensor(vv.movieId.to_numpy(), device=DEV)] = torch.tensor(vv.rating.to_numpy(), device=DEV, dtype=torch.float32)
            idg = torch.stack([(R[k].topk(20).values * disc).sum() for k in range(len(U))])
        rat = []
        for k, s in S.items():
            top = s.masked_fill(d.excl, -float("inf")).topk(20, 1).indices
            if gain == "bin": v = (T.gather(1, top) * disc).sum(1) / idcg
            else: v = (R.gather(1, top) * disc).sum(1) / idg
            a = v[ok].mean().item(); rat.append(pub[k] / a)
        r = np.array(rat); users_in = int(ok.sum().item())
        print(f"thr {thr} gain {gain:6s} users {users_in} | ratio public/A: " + " ".join(f"{k}:{x:.3f}" for k, x in zip(S, r)) + f" | CV {r.std()/r.mean():.3f}", flush=True)
