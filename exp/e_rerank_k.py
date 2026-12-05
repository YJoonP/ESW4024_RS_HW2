"""Recent-popularity item features (counts in users' last k / first 15). History-similarity features + deeper set attention. Reranker training variants (graded target, mix, set attention, #train windows) on X28. Reranker variants on the 6 A-like windows, users-disjoint LOAO (3 nets per fold), relative to the length-rule ensemble.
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
        if os.environ.get("RECPOP_ON"):
            for k in (5, 15, 40):
                tk = srt.groupby("userId").tail(k); c = np.bincount(tk.movieId, minlength=ni).astype(np.float32)
                cl = np.bincount(tk.movieId, weights=(tk.rating >= 4).astype(float), minlength=ni).astype(np.float32)
                F += [T(np.log1p(c))[cand], T((cl + 1) / (c + 2))[cand], T(np.log1p(c) - np.log1p(pop) * np.log1p(len(tk)) / np.log1p(len(fit)))[cand]]
            hd = srt.groupby("userId").head(15); c = np.bincount(hd.movieId, minlength=ni).astype(np.float32)
            F += [T(np.log1p(c))[cand]]
    Xf = torch.stack(F, -1)
    if os.environ.get("SIMF_ON"):
        if (w, top) not in SIMF: SIMF[(w, top)] = simfeats(w, cand)
        Xf = torch.cat([Xf, SIMF[(w, top)]], -1)
    return Xf, d.T.gather(1, cand), cand, base, TALL[w].gather(1, cand)
SIMC = {}
def simfeats(w, cand):
    """max/mean item-item cosine between each candidate and the user's recent / liked / disliked history (per-user, no item identity)."""
    fit = D[w].fit.sort_values(["userId", "time_idx"]); uidx = {u: k for k, u in enumerate(U)}
    fit = fit[fit.userId.isin(uidx)]
    rows = torch.tensor(fit.userId.map(uidx).to_numpy(), device=DEV); cols = torch.tensor(fit.movieId.to_numpy(), device=DEV)
    rat = torch.tensor(fit.rating.to_numpy(), device=DEV, dtype=torch.float32)
    rank_from_end = torch.tensor(fit.groupby("userId").cumcount(ascending=False).to_numpy(), device=DEV)
    allf = D[w].fit
    Xa = torch.zeros(nu, ni, device=DEV); Xa[torch.tensor(allf.userId.to_numpy(), device=DEV), torch.tensor(allf.movieId.to_numpy(), device=DEV)] = 1
    lk = allf[allf.rating >= 4]; Xl = torch.zeros(nu, ni, device=DEV); Xl[torch.tensor(lk.userId.to_numpy(), device=DEV), torch.tensor(lk.movieId.to_numpy(), device=DEV)] = 1
    def cos(X):
        n = X.sum(0).clamp(min=1).sqrt(); C = (X.T @ X) / n[:, None] / n[None]; C.fill_diagonal_(0); return C
    masks = {}
    for nm, sel in (("l1", rank_from_end < 1), ("l5", rank_from_end < 5), ("l20", rank_from_end < 20), ("dis", rat <= 2.5)):
        m = torch.zeros(len(U), ni, device=DEV, dtype=torch.bool); m[rows[sel], cols[sel]] = True; masks[nm] = m
    lkr = torch.tensor(fit.assign(o=fit.rating >= 4).query("o").groupby("userId").cumcount(ascending=False).reindex(fit.index).fillna(1e9).to_numpy(), device=DEV)
    m = torch.zeros(len(U), ni, device=DEV, dtype=torch.bool); sel = lkr < 20; m[rows[sel], cols[sel]] = True; masks["lk20"] = m
    out = []
    for Cn, X in (("a", Xa), ("l", Xl)):
        C = cos(X); feats_c = []
        for b0 in range(0, len(U), 40):
            S = C[cand[b0:b0 + 40]]  # B x top x ni
            fb = []
            for nm in (("l1", "l5", "l20", "dis") if Cn == "a" else ("l5", "lk20")):
                M = masks[nm][b0:b0 + 40][:, None, :]; cnt = M.sum(-1).clamp(min=1)
                fb.append(S.masked_fill(~M, -1).amax(-1).clamp(min=0)); fb.append((S * M).sum(-1) / cnt)
            feats_c.append(torch.stack(fb, -1))
        out.append(torch.cat(feats_c)); del C; torch.cuda.empty_cache()
    return torch.cat(out, -1)  # U x top x 12
SIMF = {}
class Net(torch.nn.Module):
    def __init__(s, nf, mu, sd, h, p):
        super().__init__(); s.mu, s.sd = mu, sd
        s.f = torch.nn.Sequential(torch.nn.Linear(nf, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, 1))
    def forward(s, x): return s.f((x - s.mu) / s.sd).squeeze(-1)
class SetNet(torch.nn.Module):
    def __init__(s, nf, mu, sd, h, p, nl=1):
        super().__init__(); s.mu, s.sd = mu, sd
        s.inp = torch.nn.Sequential(torch.nn.Linear(nf, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, h))
        L = [torch.nn.TransformerEncoderLayer(h, 4, 2 * h, p, batch_first=True, norm_first=True) for _ in range(nl)]
        s.att = torch.nn.Sequential(*L)
        s.out = torch.nn.Sequential(torch.nn.GELU(), torch.nn.Linear(h, 1))
    def forward(s, x): return s.out(s.att(s.inp((x - s.mu) / s.sd))).squeeze(-1)
def train(DS, ws, epochs, h, p, wd, seed, umask, grade=0.0, arch="mlp"):
    torch.manual_seed(seed)
    X = torch.cat([DS[w][0][umask] for w in ws]); y = torch.cat([DS[w][1][umask] for w in ws]); ya = torch.cat([DS[w][4][umask] for w in ws])
    ok = y.sum(1) > 0; X, y, ya = X[ok], y[ok], ya[ok]; y = y + grade * (ya - y)
    nf = X.shape[-1]; flat = X.reshape(-1, nf); net = (SetNet(nf, flat.mean(0), flat.std(0) + 1e-6, h, p, 2 if arch == "set2" else 1) if arch.startswith("set") else Net(nf, flat.mean(0), flat.std(0) + 1e-6, h, p)).to(DEV)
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
ref = None
X28 = X17 + "r_mf,r_like,e_plain,e_like,uknn20,rp3_b3,sl_t2,vae_t3,fae2,neumf,gcn_l1".split(",")
NN = int(os.environ.get("NN", "4"))
# name, extra, noitem, epochs, h, grade, mix, arch, nn, n_train_windows
# name, extra, noitem, epochs, h, grade, mix, arch, nn, n_train_windows, seed0  (arch both: MLP ep20 + set-attn at `epochs`)
CFGS = []
for rp in ("0", "1"):
    tag = " +recpop" if rp == "1" else ""
    CFGS += [("both grade.3" + tag, X28, False, 10, 128, 0.3, 1.0, "both", NN, 5, 0, "0", rp),
             ("set ep10" + tag, X28, False, 10, 128, 0.0, 1.0, "set", NN, 5, 0, "0", rp),
             ("set ep10 seeds+100" + tag, X28, False, 10, 128, 0.0, 1.0, "set", NN, 5, 100, "0", rp)]
only = os.environ.get("ONLY")
cache = {}
for name, extra, noitem, epochs, h, grade, mix, arch, nn, ntw, sd0, sm, rp in CFGS:
    if rp == "1": os.environ["RECPOP_ON"] = "1"
    else: os.environ.pop("RECPOP_ON", None)
    if sm == "1": os.environ["SIMF_ON"] = "1"
    else: os.environ.pop("SIMF_ON", None)
    if only and name not in only.split(";"): continue
    t0 = time.time(); key = (len(extra), noitem, sm, rp)
    if key not in cache: cache.clear(); torch.cuda.empty_cache(); cache[key] = {w: feats(w, 150, extra, noitem) for w in AW}
    DS = cache[key]
    if ref is None: ref = {w: D[w].nd(DS[w][3]) for w in AW}
    held = []
    for hi, hw in enumerate(AW):
        others = [x for x in AW if x != hw]; others = (others[hi:] + others[:hi])[:ntw]
        out = torch.full((len(U),), float("nan"), device=DEV)
        for f in (False, True):
            if arch == "both":
                nets = [train(DS, others, 20, h, 0.3, 1e-2, sd0 + sd, fold != f, grade, "mlp") for sd in range(nn)] + [train(DS, others, epochs, h, 0.3, 1e-2, sd0 + sd, fold != f, grade, "set") for sd in range(nn)]
            else:
                nets = [train(DS, others, epochs, h, 0.3, 1e-2, sd0 + sd, fold != f, grade, arch) for sd in range(nn)]
            out = torch.where(fold == f, evalw(DS, nets, hw, mix, 150), out)
        dd = out - ref[hw]; held.append(dd[~torch.isnan(dd)])
    hh = torch.cat(held)
    print(f"{name:32s} feats {DS[AW[0]][0].shape[-1]}: {hh.mean().item():+.4f}±{hh.std().item()/len(hh)**.5:.4f} ("
          + " ".join(f"{w}:{x.mean().item()*1e3:+.1f}" for w, x in zip(AW, held)) + f") {time.time()-t0:.0f}s", flush=True)
print("FDONE", flush=True)
