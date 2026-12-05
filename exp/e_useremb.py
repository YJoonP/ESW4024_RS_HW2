"""(user-emb) Same-user signal: reranker with a learned per-user embedding, trained on B (earlier), evaluated on A (later). base 8 members + item feats. Reranker training variants (graded target, mix, set attention, #train windows) on X28. Reranker variants on the 6 A-like windows, users-disjoint LOAO (3 nets per fold), relative to the length-rule ensemble.
Configs: candidate depth, item features, epochs, member-group ablations."""
import os, time
from ev8 import *
torch.manual_seed(0)
AW = os.environ.get("AWS", "A,A2,A3,A4,A5,A6").split(",")
D = load_all(AW)
TALL = {}
for w in AW:
    g = D[w].val.groupby("userId").movieId.apply(list); t = torch.zeros(len(U), ni, device=DEV)
    for k, u in enumerate(U): t[k, g.get(u, [])] = 1
    TALL[w] = t
TASTE = ("va", "gc", "ea")
X9 = "fp_a,tr_a,dae,fism,srgnn,ngcf,sg_e.1_c.2,ssept_p0.3,conv_b".split(",")
SEQ8 = ["x_sr", "x_gru", "x_bert"]; CF8 = ["x_fknn", "x_rp3", "x_uknn", "x_ials", "x_recvae"]
X17 = X9 + SEQ8 + CF8
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None] for w in AW}
def lenf(w, m, a):
    f = torch.full_like(N[w], a)
    if m in TASTE: f = torch.where(N[w] < 20, f * .5, f); f = torch.where(N[w] >= 200, f * 1.5, f)
    return f
def zsc(s, excl):
    s = s.masked_fill(excl, float("nan")); mu = torch.nanmean(s, 1, keepdim=True)
    sd = torch.sqrt(torch.nanmean((s - mu) ** 2, 1, keepdim=True)); return torch.nan_to_num((s - mu) / (sd + 1e-9), nan=-10)
Z = {}
def zcache(w, nm):
    if (w, nm) not in Z: Z[(w, nm)] = zsc(D[w].score_raw(nm), D[w].excl).half()
    return Z[(w, nm)].float()
def feats(w, top, extra, noitem):
    d = D[w]; fit = d.fit
    base = sum(lenf(w, m, W0[m]) / (60 + d.rank(AB[m])) for m in MODELS)
    cand = base.masked_fill(d.excl, -float("inf")).topk(top, 1).indices
    F, lr = [], []
    for m in MODELS + ("slim_l5",) + tuple(extra):
        nm = AB.get(m, m)
        r = d.rank(nm).gather(1, cand); lr.append(torch.log(r)); F.append(torch.log(r))
        z = zcache(w, nm).gather(1, cand); F.append(z - z.max(1, keepdim=True).values)
    Lr = torch.stack(lr)
    F += [torch.log(torch.arange(1, top + 1, device=DEV, dtype=torch.float32)).expand(len(U), top), Lr.min(0).values, Lr.max(0).values, Lr.std(0), (Lr <= np.log(20)).float().sum(0)]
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
    if noitem:
        F += [torch.log(N[w]).expand(-1, top), T(ulk)[:, None].expand(-1, top), T(rl)[:, None].expand(-1, top)]
    else:
        F += [LP, T(lkr)[cand], T(relpos)[cand], torch.log(N[w]).expand(-1, top), T(ulk)[:, None].expand(-1, top), T(rl)[:, None].expand(-1, top), LP - LV, (LP - LV).abs()]
    return torch.stack(F, -1), d.T.gather(1, cand), cand, base, TALL[w].gather(1, cand)
class Net(torch.nn.Module):
    def __init__(s, nf, mu, sd, h, p):
        super().__init__(); s.mu, s.sd = mu, sd
        s.f = torch.nn.Sequential(torch.nn.Linear(nf, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, 1))
    def forward(s, x): return s.f((x - s.mu) / s.sd).squeeze(-1)
class SetNet(torch.nn.Module):
    def __init__(s, nf, mu, sd, h, p):
        super().__init__(); s.mu, s.sd = mu, sd
        s.inp = torch.nn.Sequential(torch.nn.Linear(nf, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, h))
        s.att = torch.nn.TransformerEncoderLayer(h, 4, 2 * h, p, batch_first=True, norm_first=True)
        s.out = torch.nn.Sequential(torch.nn.GELU(), torch.nn.Linear(h, 1))
    def forward(s, x): return s.out(s.att(s.inp((x - s.mu) / s.sd))).squeeze(-1)
def train(DS, ws, epochs, h, p, wd, seed, umask, grade=0.0, arch="mlp"):
    torch.manual_seed(seed)
    X = torch.cat([DS[w][0][umask] for w in ws]); y = torch.cat([DS[w][1][umask] for w in ws]); ya = torch.cat([DS[w][4][umask] for w in ws])
    ok = y.sum(1) > 0; X, y, ya = X[ok], y[ok], ya[ok]; y = y + grade * (ya - y)
    nf = X.shape[-1]; flat = X.reshape(-1, nf); net = (SetNet if arch == "set" else Net)(nf, flat.mean(0), flat.std(0) + 1e-6, h, p).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=wd)
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(X), device=DEV).split(256):
            lp = torch.log_softmax(net(X[b]), 1); loss = -((lp * y[b]).sum(1) / y[b].sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()
def evalw(DS, nets, w, mix, top):
    X, y, cand, base, _ = DS[w]
    with torch.no_grad(): s = sum(n(X) for n in nets) / len(nets)
    r = torch.argsort(torch.argsort(-s, 1), 1).float() + 1
    s2 = 1 / (30 + r) + mix / (30 + torch.arange(1, top + 1, device=DEV, dtype=torch.float32))[None, :]
    full = torch.full((len(U), ni), -1e9, device=DEV); full.scatter_(1, cand, s2 + 1e3)
    return D[w].nd(full)
NN = int(os.environ.get("NN", "5")); UD = int(os.environ.get("UD", "16"))
DS = {w: feats(w, 150, (), False) for w in ("A", "B")}
ref = D["A"].nd(DS["A"][3]); okA = ~torch.isnan(ref)
class UNet(torch.nn.Module):
    """MLP over candidate features + per-user embedding (and per-user linear re-weighting of the features)."""
    def __init__(s, nf, mu, sd, h, p, ud, mode):
        super().__init__(); s.mu, s.sd, s.mode = mu, sd, mode
        s.E = torch.nn.Embedding(len(U), ud); torch.nn.init.normal_(s.E.weight, std=0.01)
        s.W = torch.nn.Embedding(len(U), nf); torch.nn.init.zeros_(s.W.weight)
        s.f = torch.nn.Sequential(torch.nn.Linear(nf + (ud if mode in ("emb", "both") else 0), h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, 1))
        s.ed = torch.nn.Dropout(0.3)
    def forward(s, x, uid):
        z = (x - s.mu) / s.sd
        out = 0
        if s.mode in ("emb", "both"): z2 = torch.cat([z, s.ed(s.E(uid))[:, None, :].expand(-1, z.shape[1], -1)], -1)
        else: z2 = z
        out = s.f(z2).squeeze(-1)
        if s.mode in ("lin", "both"): out = out + (z * s.W(uid)[:, None, :]).sum(-1)
        return out
def trainu(seed, mode, umask, epochs=20, wdE=1e-2):
    torch.manual_seed(seed)
    X, y, cand, base, ya = DS["B"]; ok = umask & (y.sum(1) > 0); uid = torch.arange(len(U), device=DEV)[ok]
    X, y = X[ok], (y + 0.3 * (ya - y))[ok]
    flat = X.reshape(-1, X.shape[-1]); net = UNet(X.shape[-1], flat.mean(0), flat.std(0) + 1e-6, 128, 0.3, UD, mode).to(DEV)
    opt = torch.optim.AdamW([{"params": [p for n, p in net.named_parameters() if not n.startswith(("E.", "W."))], "weight_decay": 1e-2},
                             {"params": list(net.E.parameters()) + list(net.W.parameters()), "weight_decay": wdE}], 2e-3)
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(X), device=DEV).split(256):
            lp = torch.log_softmax(net(X[b], uid[b]), 1); loss = -((lp * y[b]).sum(1) / y[b].sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()
def evalu(nets):
    X, y, cand, base, _ = DS["A"]; uid = torch.arange(len(U), device=DEV)
    with torch.no_grad(): s = sum(n(X, uid) for n in nets) / len(nets)
    r = torch.argsort(torch.argsort(-s, 1), 1).float() + 1
    s2 = 1 / (30 + r) + 1 / (30 + torch.arange(1, 151, device=DEV, dtype=torch.float32))[None, :]
    full = torch.full((len(U), ni), -1e9, device=DEV); full.scatter_(1, cand, s2 + 1e3)
    return D["A"].nd(full)
allu = torch.ones(len(U), dtype=torch.bool, device=DEV)
res = {}
for mode, wdE in (("none", 1e-2), ("emb", 1e-2), ("emb", 1e-1), ("lin", 1e-1), ("lin", 1.0), ("both", 1e-1)):
    v = evalu([trainu(s, mode, allu, wdE=wdE) for s in range(NN)]); k = f"{mode} wdE={wdE}"; res[k] = v
    d = (v - ref)[okA]; print(f"{k:18s}: A {v[okA].mean().item():.4f} vs len-rule {ref[okA].mean().item():.4f}: {d.mean().item():+.4f}±{d.std().item()/len(d)**.5:.4f}", flush=True)
    if mode != "none":
        dd = (v - res["none wdE=0.01"])[okA]; print(f"   vs no user params: {dd.mean().item():+.4f}±{dd.std().item()/len(dd)**.5:.4f}", flush=True)
print("UEDONE", flush=True)
