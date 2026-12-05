import sys, torch, numpy as np
sys.path.insert(0, "/home/youngjoon/recommendation/exp")
from ev8 import *
ws = sys.argv[1].split(",") if len(sys.argv) > 1 else WIN
D = load_all(ws)
def z(d, name):
    s = d.score_raw(name).masked_fill(d.excl, float("nan"))
    mu = torch.nanmean(s, 1, keepdim=True); sd = torch.sqrt(torch.nanmean((s - mu) ** 2, 1, keepdim=True))
    return torch.nan_to_num((s - mu) / (sd + 1e-9), nan=-1e9)
ref = {w: D[w].nd(D[w].rrf()) for w in ws}
print("W0", summ(D, lambda d: d.nd(d.rrf()), ws=ws)[1], flush=True)
def slot(m, bag, wt=None):
    def f(d):
        wts = dict(W0); a = wts.pop(m) if wt is None else wt; wts.pop(m, None)
        sc = sum(z(d, n) for n in bag) / len(bag)
        return d.nd(d.rrf(wts) + a / (60 + to_rank(sc, d.excl)))
    return f
exps = [l.split("|") for l in sys.argv[2].split(";")] if len(sys.argv) > 2 else []
for m, bag, wt in exps:
    print(f"{m} <- {bag} w={wt}", summ(D, slot(m, bag.split("+"), None if wt == "-" else float(wt)), ref, ws=ws)[1], flush=True)
