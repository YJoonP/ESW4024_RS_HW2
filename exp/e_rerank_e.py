"""Listwise MLP reranker trained only on A-like windows; leave-one-A-out. Base = ensemble + length rule."""
import os
from ev8 import *
torch.manual_seed(0)
AW = os.environ.get("AWS", "A,A2,A3,A4").split(","); TOP = 150
D = load_all(AW)
TASTE = ("va", "gc", "ea")
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None] for w in AW}
def lenf(w, m, a):
    f = torch.full_like(N[w], a)
    if m in TASTE: f = torch.where(N[w] < 20, f * .5, f); f = torch.where(N[w] >= 200, f * 1.5, f)
    return f
def zsc(s, excl):
    s = s.masked_fill(excl, float("nan")); mu = torch.nanmean(s, 1, keepdim=True)
    sd = torch.sqrt(torch.nanmean((s - mu) ** 2, 1, keepdim=True)); return torch.nan_to_num((s - mu) / (sd + 1e-9), nan=-10)
def feats(w):
    d = D[w]; fit = d.fit
    base = sum(lenf(w, m, W0[m]) / (60 + d.rank(AB[m])) for m in MODELS)
    cand = base.masked_fill(d.excl, -float("inf")).topk(TOP, 1).indices
    F, lr = [], []
    EXTRA = tuple(x for x in os.environ.get("EXTRA", "").split(",") if x)
    for m in MODELS + ("slim_l5",) + EXTRA:
        nm = AB.get(m, m)
        r = d.rank(nm).gather(1, cand); lr.append(torch.log(r)); F.append(torch.log(r))
        z = zsc(d.score_raw(nm), d.excl).gather(1, cand); F.append(z - z.max(1, keepdim=True).values)
    Lr = torch.stack(lr)
    F += [torch.log(torch.arange(1, TOP + 1, device=DEV, dtype=torch.float32)).expand(len(U), TOP), Lr.min(0).values, Lr.max(0).values, Lr.std(0), (Lr <= np.log(20)).float().sum(0)]
    pop = np.bincount(fit.movieId, minlength=ni).astype(np.float32); lp = np.log1p(pop)
    lk = np.bincount(fit.movieId, weights=(fit.rating >= 4).astype(float), minlength=ni).astype(np.float32)
    lkr = (lk + 5 * (fit.rating >= 4).mean()) / (pop + 5)
    rel = (fit.time_idx / fit.groupby("userId").time_idx.transform("max").clip(lower=1)).to_numpy()
    relpos = (np.bincount(fit.movieId, weights=rel, minlength=ni) / np.maximum(pop, 1)).astype(np.float32)
    srt = fit.sort_values("time_idx")
    lvl = srt.groupby("userId").tail(10).groupby("userId").movieId.apply(lambda s: lp[s.to_numpy()].mean()).reindex(U).to_numpy()
    rl = srt.groupby("userId").tail(10).groupby("userId").rating.apply(lambda s: (s >= 4).mean()).reindex(U).to_numpy()
    ulk = fit.groupby("userId").rating.apply(lambda s: (s >= 4).mean()).reindex(U).to_numpy()
    T = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=DEV)
    LP = T(lp)[cand]; LV = T(lvl)[:, None]
    if os.environ.get("NOITEM"):
        F += [torch.log(N[w]).expand(-1, TOP), T(ulk)[:, None].expand(-1, TOP), T(rl)[:, None].expand(-1, TOP)]
    else:
        F += [LP, T(lkr)[cand], T(relpos)[cand], torch.log(N[w]).expand(-1, TOP), T(ulk)[:, None].expand(-1, TOP), T(rl)[:, None].expand(-1, TOP), LP - LV, (LP - LV).abs()]
    return torch.stack(F, -1), d.T.gather(1, cand), cand, base
DS = {w: feats(w) for w in AW}
nf = DS["A"][0].shape[-1]; print("features", nf, flush=True)
ref = {w: D[w].nd(DS[w][3]) for w in AW}
class Net(torch.nn.Module):
    def __init__(s, mu, sd, h, p):
        super().__init__(); s.mu, s.sd = mu, sd
        s.f = torch.nn.Sequential(torch.nn.Linear(nf, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, 1))
    def forward(s, x): return s.f((x - s.mu) / s.sd).squeeze(-1)
def train(ws, epochs, h, p, wd, seed=0, umask=None):
    torch.manual_seed(seed)
    um = torch.ones(len(U), dtype=torch.bool, device=DEV) if umask is None else umask
    X = torch.cat([DS[w][0][um] for w in ws]); y = torch.cat([DS[w][1][um] for w in ws]); ok = y.sum(1) > 0; X, y = X[ok], y[ok]
    flat = X.reshape(-1, nf); net = Net(flat.mean(0), flat.std(0) + 1e-6, h, p).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=wd)
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(X), device=DEV).split(256):
            lp = torch.log_softmax(net(X[b]), 1); loss = -((lp * y[b]).sum(1) / y[b].sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()
def evalw(nets, w, mix):
    X, y, cand, base = DS[w]
    with torch.no_grad(): s = sum(n(X) for n in nets) / len(nets)
    r = torch.argsort(torch.argsort(-s, 1), 1).float() + 1
    s2 = 1 / (30 + r) + mix / (30 + torch.arange(1, TOP + 1, device=DEV, dtype=torch.float32))[None, :]
    full = torch.full((len(U), ni), -1e9, device=DEV); full.scatter_(1, cand, s2 + 1e3)
    return D[w].nd(full)
fold = torch.tensor(np.random.default_rng(0).integers(0, 2, len(U)), device=DEV).bool()
for epochs, h, p, wd in [(20, 128, 0.3, 1e-2), (20, 256, 0.3, 1e-2)]:
    for mix in (1.0,):
        res = {}
        for tag, same in (("users disjoint", False),):
            held = []
            for hw in AW:
                out = torch.full((len(U),), float("nan"), device=DEV)
                for f in (False, True):
                    tr_mask = (fold == f) if same else (fold != f)
                    nets = [train([x for x in AW if x != hw], epochs, h, p, wd, seed=s, umask=tr_mask) for s in range(3)]
                    v = evalw(nets, hw, mix); out = torch.where(fold == f, v, out)
                d = out - ref[hw]; held.append(d[~torch.isnan(d)])
            hh = torch.cat(held)
            res[tag] = f"{hh.mean().item():+.4f}±{hh.std().item()/len(hh)**.5:.4f} (" + " ".join(f"{w}:{x.mean().item()*1e3:+.1f}" for w, x in zip(AW, held)) + ")"
        print(f"AWS={len(AW)} nEXTRA={len(os.environ.get('EXTRA','').split(','))} NOITEM={os.environ.get('NOITEM','')} ep{epochs} h{h} mix{mix}: users disjoint {res['users disjoint']}", flush=True)
