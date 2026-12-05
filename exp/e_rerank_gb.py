"""(gb) LightGBM lambdarank reranker (CPU, 4 threads) vs/with the NN reranker v2 (both, grade .3, item feats). Reranker training variants (graded target, mix, set attention, #train windows) on X28. Reranker variants on the 6 A-like windows, users-disjoint LOAO (3 nets per fold), relative to the length-rule ensemble.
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
import lightgbm as lgb
fold = torch.tensor(np.random.default_rng(0).integers(0, 2, len(U)), device=DEV).bool()
X28 = X17 + "r_mf,r_like,e_plain,e_like,uknn20,rp3_b3,sl_t2,vae_t3,fae2,neumf,gcn_l1".split(",")
NN = int(os.environ.get("NN", "5"))
P = dict(objective="lambdarank", metric="ndcg", eval_at=[20], lambdarank_truncation_level=30, num_leaves=int(os.environ.get("LEAVES", "31")),
         learning_rate=0.05, min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
         num_threads=4, verbose=-1, seed=0)
NR = int(os.environ.get("NROUND", "300"))
def zs(s): return (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-6)
def nd_from(DS, hw, s, mix=1.0, top=150):
    _, _, cand, _, _ = DS[hw]
    r = torch.argsort(torch.argsort(-s, 1), 1).float() + 1
    s2 = 1 / (30 + r) + mix / (30 + torch.arange(1, top + 1, device=DEV, dtype=torch.float32))[None, :]
    full = torch.full((len(U), ni), -1e9, device=DEV); full.scatter_(1, cand, s2 + 1e3)
    return D[hw].nd(full)
DS = {w: feats(w, 150, X28, False) for w in AW}
ref = {w: D[w].nd(DS[w][3]) for w in AW}
VAR = ["nn", "gbm", "nn+.3gbm", "nn+.5gbm", "nn+1gbm"]
held = {v: [] for v in VAR}; t0 = time.time()
for hi, hw in enumerate(AW):
    others = [x for x in AW if x != hw]
    out = {v: torch.full((len(U),), float("nan"), device=DEV) for v in VAR}
    for f in (False, True):
        um = fold != f
        nets = [train(DS, others, 20, 128, 0.3, 1e-2, s, um, 0.3, "mlp") for s in range(NN)] + [train(DS, others, 10, 128, 0.3, 1e-2, s, um, 0.3, "set") for s in range(NN)]
        with torch.no_grad(): snn = zs(sum(n(DS[hw][0]) for n in nets) / len(nets))
        Xs, ys = [], []
        for w in others:
            X, y, cand, base, ya = DS[w]; ok = um & (y.sum(1) > 0)
            lab = (y[ok] + ya[ok]).clamp(max=2)                       # liked 2, watched-not-liked 1, else 0
            Xs.append(X[ok].reshape(-1, X.shape[-1]).cpu().numpy()); ys.append(lab.reshape(-1).cpu().numpy())
        Xtr = np.concatenate(Xs); ytr = np.concatenate(ys).astype(int); grp = np.full(len(ytr) // 150, 150)
        bst = lgb.train(P, lgb.Dataset(Xtr, ytr, group=grp), NR)
        Xh = DS[hw][0]; sg = torch.tensor(bst.predict(Xh.reshape(-1, Xh.shape[-1]).cpu().numpy()).reshape(len(U), 150), device=DEV, dtype=torch.float32); sg = zs(sg)
        res = {"nn": snn, "gbm": sg, "nn+.3gbm": snn + .3 * sg, "nn+.5gbm": snn + .5 * sg, "nn+1gbm": snn + sg}
        for v in VAR: out[v] = torch.where(fold == f, nd_from(DS, hw, res[v]), out[v])
    for v in VAR:
        dd = out[v] - ref[hw]; held[v].append(dd[~torch.isnan(dd)])
    print(f"window {hw} done {time.time()-t0:.0f}s", flush=True)
for v in VAR:
    hh = torch.cat(held[v])
    print(f"{v:12s}: {hh.mean().item():+.4f}±{hh.std().item()/len(hh)**.5:.4f} (" + " ".join(f"{w}:{x.mean().item()*1e3:+.1f}" for w, x in zip(AW, held[v])) + ")", flush=True)
for v in VAR[1:]:
    d = torch.cat(held[v]) - torch.cat(held["nn"]); print(f"  {v} - nn: {d.mean().item():+.4f}±{d.std().item()/len(d)**.5:.4f}", flush=True)
print("GBDONE", flush=True)
