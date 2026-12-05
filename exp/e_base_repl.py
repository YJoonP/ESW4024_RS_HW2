"""Length-rule RRF base with one base member replaced (or a member added), 6 A-like windows, paired vs current base. Also each member alone.
env CANDS = 'fa:fae_mc1,fa:fae_mc1_lr3,sk:sknn_lu1_lv40,...'"""
import os
os.environ.setdefault("STK3", "1")
from ev8 import *
import ev8
for _p in [p for p in os.environ.get("BASEREPL", "").split(",") if p]:   # reference base uses the replaced member
    _k, _v = _p.split(":"); AB[_k] = _v; print("reference base", _k, "->", _v, flush=True)
    _op = ev8.path; ev8.path = (lambda op, nv: (lambda name, w: f"cache/{name}_{w}.npy" if name == nv else op(name, w)))(_op, _v)
AW = os.environ.get("AWS", "A,A2,A3,A4,A5,A6").split(",")
D = load_all(AW); TASTE = ("va", "gc", "ea")
def rk(d, name):   # rank for a non-base cache name
    if name not in d.R: d.R[name] = to_rank(np.load(f"cache/{name}_{d.w}.npy"), d.excl)
    return d.R[name]
CANDS = [tuple(p.split(":")) for p in os.environ["CANDS"].split(",")]
res = {c: [] for c in CANDS}; alone = {c: [] for c in CANDS}; ref_alone = {c: [] for c in CANDS}
for w in AW:
    d = D[w]; ok = ~torch.isnan(d.idcg)
    n = torch.tensor(d.fit.groupby("userId").size().reindex(U).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
    def lenf(m, a):
        f = torch.full_like(n, a)
        if m in TASTE: f = torch.where(n < 20, f * .5, f); f = torch.where(n >= 200, f * 1.5, f)
        return f
    R = {m: d.rank(AB[m]) for m in MODELS}
    b0 = d.nd(sum(lenf(m, W0[m]) / (60 + R[m]) for m in MODELS))
    for c in CANDS:
        m, nm = c; rn = rk(d, nm)
        if m == "add":
            b1 = d.nd(sum(lenf(mm, W0[mm]) / (60 + R[mm]) for mm in MODELS) + 0.5 / (60 + rn))
        else:
            b1 = d.nd(sum(lenf(mm, W0[mm]) / (60 + (rn if mm == m else R[mm])) for mm in MODELS))
        res[c].append((b1 - b0)[ok]); alone[c].append(d.nd(-rn)[ok].mean().item())
        ref_alone[c].append(d.nd(-R[m])[ok].mean().item() if m != "add" else float("nan"))
for c in CANDS:
    dd = torch.cat(res[c])
    print(f"{c[0]:4s}->{c[1]:16s} base RRF paired {dd.mean().item():+.4f}±{dd.std().item()/len(dd)**.5:.4f} (" + " ".join(f"{w}:{x.mean().item()*1e3:+.1f}" for w, x in zip(AW, res[c])) +
          f") | alone {np.mean(alone[c]):.4f} vs replaced member {np.nanmean(ref_alone[c]) if c[0] != 'add' else float('nan'):.4f}", flush=True)
print("BRDONE", flush=True)
