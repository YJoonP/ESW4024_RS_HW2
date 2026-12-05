import numpy as np, pandas as pd, torch
from rs.common import load, Bench, seen_mask
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3)); dev = "cuda:0"
MODELS = ("sl", "sa", "va", "gc", "ea", "fa", "sk")
AB = dict(sl="sl_lw.5", sa="sas_rin_t4", va="vae_vae", gc="m_gcn_ssm256_ep600", ea="m_ease_liked_l100", fa="fae3", sk="m_sknn_d")
disc = torch.tensor(1 / np.log2(np.arange(2, 22)), device=dev, dtype=torch.float32)
D = {}
for w in ["A", "B"] + [f"C{k}" for k in range(1, 7)]:
    if w in "AB":
        fit, val = b.windows[w]; S = {m: np.load(f"cache/{AB[m]}_{w}.npy") for m in MODELS}
    else:
        fit, val = pd.read_pickle(f"cache/stk_fit_{w}.pkl"), pd.read_pickle(f"cache/stk_val_{w}.pkl"); S = {m: np.load(f"cache/stk_{m}_{w}.npy") for m in MODELS}
    excl = torch.tensor(seen_mask(fit, b.users, ni), device=dev)
    g = val[val.rating >= 4].groupby("userId").movieId.apply(set)
    Tm = torch.zeros(len(b.users), ni, device=dev)
    for k, u in enumerate(b.users): Tm[k, list(g.get(u, ()))] = 1
    nt = Tm.sum(1).cpu().numpy(); idcg = torch.tensor([disc[: int(min(n, 20))].sum().item() if n else np.nan for n in nt], device=dev)
    R = []
    for m in MODELS:
        s = torch.tensor(S[m], device=dev, dtype=torch.float32).masked_fill(excl, -float("inf"))
        r = torch.empty_like(s); r.scatter_(1, s.argsort(1, descending=True), torch.arange(1, ni + 1, device=dev, dtype=torch.float32).expand_as(s)); R.append(r.cpu())
    D[w] = (torch.stack(R), Tm.cpu(), idcg.cpu(), excl.cpu())
def nd(w, wts, k=60.0):
    R, Tm, idcg, excl = D[w]; R = R.to(dev)
    s = sum(a / (k + R[j]) for j, a in enumerate(wts) if a)
    top = s.masked_fill(excl.to(dev), -1).topk(20, 1).indices
    v = (Tm.to(dev).gather(1, top) * disc).sum(1) / idcg.to(dev)
    return torch.nanmean(v).item()
Cw = [f"C{k}" for k in range(1, 7)]
def obj(wts, k=60.0, ws=Cw): return float(np.mean([nd(w, wts, k) for w in ws]))
cur = [1, 1, .5, .5, .5, 1, .5]; best = obj(cur)
print("submitted weights: C-mean", round(best, 4), "A", round(nd("A", cur), 4), "B", round(nd("B", cur), 4), flush=True)
for k in (20, 40, 100, 200): print(" k", k, "C-mean", round(obj(cur, k), 4), "A", round(nd("A", cur, k), 4), "B", round(nd("B", cur, k), 4), flush=True)
for rnd in range(3):
    for j in range(7):
        for a in (0, .25, .5, .75, 1, 1.5, 2, 3):
            t = list(cur); t[j] = a; o = obj(t)
            if o > best + 1e-5: best, cur = o, t
    print("round", rnd, dict(zip(MODELS, cur)), "C-mean", round(best, 4), "| holdout A", round(nd("A", cur), 4), "B", round(nd("B", cur), 4), flush=True)
allw = Cw + ["A", "B"]; cur2 = [1, 1, .5, .5, .5, 1, .5]; best2 = obj(cur2, ws=allw)
for rnd in range(3):
    for j in range(7):
        for a in (0, .25, .5, .75, 1, 1.5, 2, 3):
            t = list(cur2); t[j] = a; o = obj(t, ws=allw)
            if o > best2 + 1e-5: best2, cur2 = o, t
print("all-8-window optimum", dict(zip(MODELS, cur2)), "mean", round(best2, 4), "vs submitted", round(obj([1, 1, .5, .5, .5, 1, .5], ws=allw), 4))
for m in range(7):
    t = [0] * 7; t[m] = 1; print(" alone", MODELS[m], "C-mean", round(obj(t), 4))
