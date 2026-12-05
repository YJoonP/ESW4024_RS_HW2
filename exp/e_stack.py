"""Listwise MLP reranker over RRF top-K candidates, user-fold CV across 8 windows (GPU)."""
import sys
from ev8 import *
torch.manual_seed(0)
TOP = 150
D = load_all()
def zsc(s, excl):
    s = s.masked_fill(excl, float("nan")); mu = torch.nanmean(s, 1, keepdim=True)
    sd = torch.sqrt(torch.nanmean((s - mu) ** 2, 1, keepdim=True)); return torch.nan_to_num((s - mu) / (sd + 1e-9), nan=-10)
def feats(d):
    fit = d.fit; rows = torch.arange(len(U), device=DEV)[:, None]
    base = d.rrf(); cand = base.masked_fill(d.excl, -float("inf")).topk(TOP, 1).indices
    F = []
    lr = []
    for m in MODELS:
        r = d.rank(AB[m]).gather(1, cand); lr.append(torch.log(r)); F.append(torch.log(r))
        z = zsc(d.score_raw(AB[m]), d.excl).gather(1, cand); F.append(z - z[:, :1].max(1, keepdim=True).values)
    L = torch.stack(lr); F += [torch.log(torch.arange(1, TOP + 1, device=DEV, dtype=torch.float32)).expand(len(U), TOP),
          L.min(0).values, L.max(0).values, L.std(0), (L <= np.log(20)).float().sum(0)]
    pop = np.bincount(fit.movieId, minlength=ni).astype(np.float32); lp = np.log1p(pop)
    lk = np.bincount(fit.movieId, weights=(fit.rating >= 4).astype(float), minlength=ni).astype(np.float32)
    mu = (fit.rating >= 4).mean(); lkr = (lk + 5 * mu) / (pop + 5)
    rel = (fit.time_idx / fit.groupby("userId").time_idx.transform("max").clip(lower=1)).to_numpy()
    relpos = (np.bincount(fit.movieId, weights=rel, minlength=ni) / np.maximum(pop, 1)).astype(np.float32)
    ug = fit.groupby("userId").agg(n=("rating", "size"), lk=("rating", lambda x: (x >= 4).mean())).reindex(U)
    srt = fit.sort_values("time_idx")
    lvl = srt.groupby("userId").tail(10).groupby("userId").movieId.apply(lambda s: lp[s.to_numpy()].mean()).reindex(U).to_numpy()
    rl = srt.groupby("userId").tail(10).groupby("userId").rating.apply(lambda s: (s >= 4).mean()).reindex(U).to_numpy()
    T = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=DEV)
    ci = cand
    LP = T(lp)[ci]; F += [LP, T(lkr)[ci], T(relpos)[ci]]
    un = T(np.log(ug.n.to_numpy()))[:, None].expand(-1, TOP); F += [un, T(ug.lk.to_numpy())[:, None].expand(-1, TOP), T(rl)[:, None].expand(-1, TOP)]
    LV = T(lvl)[:, None]; F += [LP - LV, (LP - LV).abs()]
    X = torch.stack(F, -1)
    y = d.T.gather(1, cand)
    return X, y, cand
DS = {w: feats(D[w]) for w in WIN}
nf = DS["A"][0].shape[-1]; print("features", nf, flush=True)
allX = torch.cat([DS[w][0].reshape(-1, nf) for w in WIN]); mu, sd = allX.mean(0), allX.std(0) + 1e-6
fold = torch.tensor(np.random.default_rng(0).integers(0, 2, len(U)), device=DEV)
class Net(torch.nn.Module):
    def __init__(s, h=64, p=0.1):
        super().__init__(); s.f = torch.nn.Sequential(torch.nn.Linear(nf, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, 1))
    def forward(s, x): return s.f((x - mu) / sd).squeeze(-1)
def train(trainw, users_mask, epochs, h, p, wd, seed=0):
    torch.manual_seed(seed)
    X = torch.cat([DS[w][0][users_mask] for w in trainw]); y = torch.cat([DS[w][1][users_mask] for w in trainw])
    ok = y.sum(1) > 0; X, y = X[ok], y[ok]
    net = Net(h, p).to(DEV); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=wd)
    for ep in range(epochs):
        net.train()
        for b in torch.randperm(len(X), device=DEV).split(256):
            lp = torch.log_softmax(net(X[b]), 1); loss = -((lp * y[b]).sum(1) / y[b].sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()
def score_window(net, w):
    X, y, cand = DS[w]
    with torch.no_grad(): s = net(X)
    full = torch.full((len(U), ni), -1e9, device=DEV); full.scatter_(1, cand, s + 1e3)
    return D[w].nd(full)
ref = {w: D[w].nd(D[w].rrf()) for w in WIN}
for epochs, h, p, wd in [(5, 64, 0.1, 1e-4), (15, 64, 0.1, 1e-4), (30, 64, 0.2, 1e-3), (15, 128, 0.3, 1e-3)]:
    out = {w: torch.full((len(U),), float("nan"), device=DEV) for w in WIN}
    for f in (0, 1):
        net = train(WIN, fold != f, epochs, h, p, wd)
        for w in WIN:
            v = score_window(net, w); out[w] = torch.where(fold == f, v, out[w])
    print(f"ep{epochs} h{h} p{p} wd{wd} (all windows, user-fold)", summ(D, lambda d: out[d.w], ref)[1], flush=True)
    out = {w: torch.full((len(U),), float("nan"), device=DEV) for w in WIN}
    for f in (0, 1):
        net = train(CW, fold != f, epochs, h, p, wd)
        for w in WIN:
            v = score_window(net, w); out[w] = torch.where(fold == f, v, out[w])
    print(f"ep{epochs} h{h} p{p} wd{wd} (C only -> A,B)   ", summ(D, lambda d: out[d.w], ref, ws=["A", "B"])[1], flush=True)
