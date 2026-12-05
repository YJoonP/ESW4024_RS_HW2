"""8-window GPU evaluator: A, B (Bench) + C1..C6 (stack_gen windows). Targets = rating>=4 in held-out."""
import os, numpy as np, pandas as pd, torch
from rs.common import load, Bench, seen_mask
MODELS = ("sl", "sa", "va", "gc", "ea", "fa", "sk")
W0 = dict(sl=1.0, sa=1.0, va=0.5, gc=0.5, ea=0.5, fa=1.0, sk=0.5)
AB = dict(sl="sl_lw.5", sa="sas_rin_t4", va="vae_vae", gc="m_gcn_ssm256_ep600", ea="m_ease_neg", fa="fae3", sk="m_sknn_d")
WIN = ["A", "B"] + [f"C{k}" for k in range(1, 7)]
CW = WIN[2:]
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3)); U = b.users
DEV = os.environ.get("DEV", "cuda:1")
disc = torch.tensor(1 / np.log2(np.arange(2, 22)), device=DEV, dtype=torch.float32)

def fitval(w):
    if w in ("A", "B"): return b.windows[w]
    return pd.read_pickle(f"cache/stk_fit_{w}.pkl"), pd.read_pickle(f"cache/stk_val_{w}.pkl")

def path(name, w):
    """name: cache name for A/B and new members (cache/{name}_{w}.npy); base members on C use stk_ files."""
    if w not in ("A", "B"):
        base = {v: k for k, v in AB.items()}
        if name in base:
            m = base[name]
            if os.environ.get("STK3") and m in ("sa", "va", "gc", "fa") and os.path.exists(f"cache/stk3_{m}_{w}.npy"):
                return f"cache/stk3_{m}_{w}.npy"
            return f"cache/stk_en_{w}.npy" if m == "ea" else f"cache/stk_{m}_{w}.npy"
    return f"cache/{name}_{w}.npy"

def to_rank(s, excl):
    s = torch.as_tensor(s, device=DEV, dtype=torch.float32).masked_fill(excl, -float("inf"))
    r = torch.empty_like(s); r.scatter_(1, s.argsort(1, descending=True), torch.arange(1, ni + 1, device=DEV, dtype=torch.float32).expand_as(s)); return r

class W:
    def __init__(self, w):
        self.w = w; fit, val = fitval(w); self.fit, self.val = fit, val
        self.excl = torch.tensor(seen_mask(fit, U, ni), device=DEV)
        g = val[val.rating >= 4].groupby("userId").movieId.apply(set)
        self.T = torch.zeros(len(U), ni, device=DEV)
        for k, u in enumerate(U): self.T[k, list(g.get(u, ()))] = 1
        nt = self.T.sum(1); self.idcg = torch.stack([disc[: int(min(n, 20))].sum() if n else torch.tensor(float("nan"), device=DEV) for n in nt.tolist()])
        self.R = {}
    def rank(self, name):
        if name not in self.R: self.R[name] = to_rank(np.load(path(name, self.w)), self.excl)
        return self.R[name]
    def score_raw(self, name):
        return torch.as_tensor(np.load(path(name, self.w)), device=DEV, dtype=torch.float32)
    def nd(self, s):
        top = s.masked_fill(self.excl, -float("inf")).topk(20, 1).indices
        return (self.T.gather(1, top) * disc).sum(1) / self.idcg
    def rrf(self, wts=W0, names=AB, ks=None):
        return sum(a / ((ks or {}).get(m, 60.0) + self.rank(names[m])) for m, a in wts.items() if a)

def load_all(ws=WIN): return {w: W(w) for w in ws}

def summ(D, f, ref=None, ws=WIN):
    """f(Wobj)->per-user ndcg; prints per-window means and pooled paired diff vs ref."""
    out, diffs, cd = {}, [], []
    for w in ws:
        v = f(D[w]); out[w] = torch.nanmean(v).item()
        if ref is not None:
            d = (v - ref[w]); d = d[~torch.isnan(d)]; diffs.append(d)
            if w in CW: cd.append(d)
    s = " ".join(f"{w}:{out[w]:.4f}" for w in ws)
    if ref is not None:
        dd = torch.cat(diffs); cc = torch.cat(cd) if cd else dd
        ab = torch.cat([diffs[i] for i, w in enumerate(ws) if w in ("A", "B")]) if any(w in ("A","B") for w in ws) else dd
        s += f" | all {dd.mean().item():+.4f}±{dd.std().item()/len(dd)**.5:.4f} C {cc.mean().item():+.4f} AB {ab.mean().item():+.4f}±{ab.std().item()/len(ab)**.5:.4f}"
    return out, s

def per_user(D, f, ws=WIN): return {w: f(D[w]) for w in ws}
