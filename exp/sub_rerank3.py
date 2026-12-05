"""v3 = v2 + optional item target encoding (TE env = smoothing; validated in exp/e_rerank_m2.py). Submission with the listwise reranker v2: MLP (ep20) + set-attention (ep `epochs`) nets, graded target (GRADE env), trained on
all users of the A-like windows in AWS (STK3), applied to full-train members. argv: out_name epochs h mix [n_nets per arch].
Env NOITEM=1 drops item features, EXTRA = feature members, ARCH = both|mlp|set (validated in exp/e_rerank_i.py)."""
import os
import os, sys
import numpy as np, pandas as pd, torch
from ev8 import *
from rs.common import seen_mask
out, EP, H, MIX = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
NN = int(sys.argv[5]) if len(sys.argv) > 5 else 5
AW = os.environ.get("AWS", "A,A2,A3,A4").split(","); TOP = 150
TASTE = ("va", "gc", "ea")
FULLN = dict(sl="sl_lw.5", sa="sas_rin_t4", va="vae", gc="gcn", ea="ease_neg", fa="fae3", sk="sknn", slim_l5="slim_l5")
for _p in [p for p in os.environ.get("BASEW", "").split(",") if p]:   # e.g. fa:2.0 -> base RRF weight
    _k, _v = _p.split(":"); W0[_k] = float(_v); print("base weight", _k, "=", _v, flush=True)
for _p in [p for p in os.environ.get("BASEREPL", "").split(",") if p]:   # base member replaced on windows and full
    _k, _v = _p.split(":"); AB[_k] = _v; FULLN[_k] = _v; print("base", _k, "->", _v, flush=True)
    import ev8 as _ev8; _op = _ev8.path
    _ev8.path = (lambda op, nv: (lambda name, w: f"cache/{name}_{w}.npy" if name == nv else op(name, w)))(_op, _v)
class Full:
    """W-like object for the real test: full train, full_* caches."""
    w = "full"
    def __init__(self):
        self.fit = tr; self.excl = torch.tensor(seen_mask(tr, U, ni), device=DEV); self.R = {}
    def _load(self, name):
        inv = {v: k for k, v in AB.items()}; key = inv.get(name, name)
        return np.load(f"cache/full_{FULLN.get(key, key)}.npy")
    def rank(self, name):
        if name not in self.R: self.R[name] = to_rank(self._load(name), self.excl)
        return self.R[name]
    def score_raw(self, name):
        return torch.as_tensor(self._load(name), device=DEV, dtype=torch.float32)
D = load_all(AW); D["full"] = Full()
GRADE = float(os.environ.get("GRADE", "0")); ARCH = os.environ.get("ARCH", "both")
TALL = {}
for w in AW:
    g = D[w].val.groupby("userId").movieId.apply(list); t = torch.zeros(len(U), ni, device=DEV)
    for k, u in enumerate(U): t[k, g.get(u, [])] = 1
    TALL[w] = t
assert (te.userId.to_numpy() == U).all()
N = {w: torch.tensor(D[w].fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None] for w in D}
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
    y = d.T.gather(1, cand) if w != "full" else None
    if y is not None: y = y + GRADE * (TALL[w].gather(1, cand) - y)
    return torch.stack(F, -1), y, cand, base
DS = {w: feats(w) for w in D}
TEA = float(os.environ.get("TE", "0"))
if TEA:
    half = torch.tensor(np.random.default_rng(7).integers(0, 2, len(U)), device=DEV).bool()
    YL = {w: D[w].T.gather(1, DS[w][2]) for w in AW}; YA = {w: TALL[w].gather(1, DS[w][2]) for w in AW}
    def te_stats(umask):
        S_ = torch.zeros(ni, device=DEV); SW = torch.zeros(ni, device=DEV); C = torch.zeros(ni, device=DEV)
        for w in AW:
            c = DS[w][2][umask].flatten()
            C.index_add_(0, c, torch.ones_like(c, dtype=torch.float32)); S_.index_add_(0, c, YL[w][umask].flatten()); SW.index_add_(0, c, YA[w][umask].flatten())
        p, pw = S_.sum() / C.sum(), SW.sum() / C.sum()
        return torch.stack([torch.log((S_ + TEA * p) / (C + TEA) / p), torch.log((SW + TEA * pw) / (C + TEA) / pw), torch.log1p(C)], -1)
    allu = torch.ones(len(U), dtype=torch.bool, device=DEV)
    ta, tb, tall_ = te_stats(half), te_stats(~half), te_stats(allu)
    for w in D:
        X, y, cand, base = DS[w]
        T_ = tall_[cand] if w == "full" else torch.where(half[:, None, None], tb[cand], ta[cand])
        DS[w] = (torch.cat([X, T_], -1), y, cand, base)
    print("TE on, smoothing", TEA, flush=True)
nf = DS["A"][0].shape[-1]
class Net(torch.nn.Module):
    def __init__(s, mu, sd, h, p):
        super().__init__(); s.mu, s.sd = mu, sd
        s.f = torch.nn.Sequential(torch.nn.Linear(nf, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, 1))
    def forward(s, x): return s.f((x - s.mu) / s.sd).squeeze(-1)
class SetNet(torch.nn.Module):
    def __init__(s, mu, sd, h, p):
        super().__init__(); s.mu, s.sd = mu, sd
        s.inp = torch.nn.Sequential(torch.nn.Linear(nf, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, h))
        s.att = torch.nn.TransformerEncoderLayer(h, 4, 2 * h, p, batch_first=True, norm_first=True)
        s.out = torch.nn.Sequential(torch.nn.GELU(), torch.nn.Linear(h, 1))
    def forward(s, x): return s.out(s.att(s.inp((x - s.mu) / s.sd))).squeeze(-1)
def train(seed, arch, epochs):
    torch.manual_seed(seed)
    X = torch.cat([DS[w][0] for w in AW]); y = torch.cat([DS[w][1] for w in AW]); ok = (torch.cat([D[w].T.gather(1, DS[w][2]) for w in AW]).sum(1) > 0); X, y = X[ok], y[ok]
    flat = X.reshape(-1, nf); net = (SetNet if arch == "set" else Net)(flat.mean(0), flat.std(0) + 1e-6, H, 0.3).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    for _ in range(epochs):
        net.train()
        for bb in torch.randperm(len(X), device=DEV).split(256):
            lp = torch.log_softmax(net(X[bb]), 1); loss = -((lp * y[bb]).sum(1) / y[bb].sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()
nets = ([train(s, "mlp", 20) for s in range(NN)] if ARCH in ("both", "mlp") else []) + ([train(s, "set", EP) for s in range(NN)] if ARCH in ("both", "set") else [])
print("nets", len(nets), "arch", ARCH, "grade", GRADE, "features", nf, flush=True)
X, _, cand, base = DS["full"]
with torch.no_grad(): s = sum(n(X) for n in nets) / len(nets)
r = torch.argsort(torch.argsort(-s, 1), 1).float() + 1
s2 = 1 / (30 + r) + MIX / (30 + torch.arange(1, TOP + 1, device=DEV, dtype=torch.float32))[None, :]
top = torch.take_along_dim(cand, torch.argsort(-s2, 1)[:, :20], 1).cpu().numpy()
df = pd.DataFrame({"id": te.id, "recommendations": [" ".join(map(str, x)) for x in top]})
best = pd.read_csv("outputs/2_submitted/0.17411_light.5_heavy1.5.csv")
ov = np.mean([len(set(a.split()) & set(b.split())) for a, b in zip(df.recommendations, best.recommendations)])
ok = (df.id.values == pd.read_csv("data/sample_submission.csv").id.values).all() and all(len(set(x)) == 20 for x in top)
excl_np = D["full"].excl.cpu().numpy(); seen_hit = np.mean([excl_np[k, top[k]].any() for k in range(len(top))])
print(out, f"overlap with 0.17411: {ov:.2f}/20 | format ok {ok} | rows with a seen item {seen_hit:.3f}", flush=True)
df.to_csv(f"outputs/1_to_submit/{out}.csv", index=False); print("wrote", out)
