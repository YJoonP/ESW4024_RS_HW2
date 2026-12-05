"""(m) member screen inside reranker v2 (both, grade .3, item feats): X28 vs X28+NEW vs replacements, paired. Reranker training variants (graded target, mix, set attention, #train windows) on X28. Reranker variants on the 6 A-like windows, users-disjoint LOAO (3 nets per fold), relative to the length-rule ensemble.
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
fold = torch.tensor(np.random.default_rng(0).integers(0, 2, len(U)), device=DEV).bool()
X28 = X17 + "r_mf,r_like,e_plain,e_like,uknn20,rp3_b3,sl_t2,vae_t3,fae2,neumf,gcn_l1".split(",")
NN = int(os.environ.get("NN", "5")); NOI = bool(os.environ.get("NOITEM"))
NEW = [x for x in os.environ.get("NEW", "").split(",") if x]
REPL = [tuple(p.split(":")) for p in os.environ.get("REPL", "").split(",") if p]
CF = [("X28", X28)] + ([("X28+" + "+".join(NEW), X28 + NEW)] if NEW else []) + [(f"X28 {a}->{b}", [b if x == a else x for x in X28]) for a, b in REPL]
if len(NEW) > 1 and os.environ.get("EACH"): CF += [(f"X28+{n}", X28 + [n]) for n in NEW]
if os.environ.get("LOO"): CF += [(f"X28-{m}", [x for x in X28 if x != m]) for m in X28]
ARCHM = os.environ.get("ARCHM", "both")
def run(extra):
    DS = {w: feats(w, 150, extra, NOI) for w in AW}; held = []
    for hi, hw in enumerate(AW):
        others = [x for x in AW if x != hw]; _, _, cand, base, _ = DS[hw]
        out = torch.full((len(U),), float("nan"), device=DEV)
        for f in (False, True):
            um = fold != f
            nets = [train(DS, others, 20, 128, 0.3, 1e-2, s, um, 0.3, "mlp") for s in range(NN)] + ([train(DS, others, 10, 128, 0.3, 1e-2, s, um, 0.3, "set") for s in range(NN)] if ARCHM == "both" else [])
            out = torch.where(fold == f, evalw(DS, nets, hw, 1.0, 150), out)
        held.append(out)
    ref = [D[w].nd(DS[w][3]) for w in AW]
    del DS; torch.cuda.empty_cache(); Z.clear()
    return held, ref
R = {}
for name, ex in CF:
    t0 = time.time(); held, ref = run(ex); R[name] = held
    d = torch.cat([(h - r)[~torch.isnan(h - r)] for h, r in zip(held, ref)])
    print(f"{name:40s} vs len-rule: {d.mean().item():+.4f}±{d.std().item()/len(d)**.5:.4f} {time.time()-t0:.0f}s", flush=True)
    if name != "X28":
        dd = torch.cat([(a - b)[~torch.isnan(a - b)] for a, b in zip(held, R["X28"])])
        print(f"   paired vs X28: {dd.mean().item():+.4f}±{dd.std().item()/len(dd)**.5:.4f} (" + " ".join(f"{w}:{torch.nanmean(a-b).item()*1e3:+.1f}" for w, a, b in zip(AW, held, R["X28"])) + ")", flush=True)
print("MDONE", flush=True)
