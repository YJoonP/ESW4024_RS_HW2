import json, sys
import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg
from rs.models import SLIST
from rs.neural import SASRec

tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
slist_kw = dict(alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11)
sas_kw = json.loads(sys.argv[1])
seeds = [int(s) for s in sys.argv[2].split(",")]
devs = {"A": "cuda:0", "B": "cuda:1"}


def z(s, excl):
    s = np.where(excl, np.nan, s.astype(np.float64))
    s = (s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9)
    return np.nan_to_num(s, nan=-1e9)


ws = np.round(np.arange(0, 0.61, 0.1), 2)
res = {}
from pathlib import Path
cache = Path(__file__).resolve().parent.parent / "cache"
cache.mkdir(exist_ok=True)
for w, (fit, _) in b.windows.items():
    excl, T = b.excl[w], b.targets[w]
    f = cache / f"ens_{w}_{sys.argv[2].replace(',', '-')}.npz"
    if f.exists():
        c = np.load(f); sl, sa = c["sl"], c["sa"]
    else:
        sl = z(SLIST(nu, ni, **slist_kw).fit(fit).score(b.users), excl)
        sa = np.mean([z(SASRec(nu, ni, device=devs[w], seed=s, **sas_kw).fit(fit).score(b.users), excl) for s in seeds], 0)
        np.savez(f, sl=sl, sa=sa)
    res[w] = {x: per_user_ndcg(topk((1 - x) * sl + x * sa, excl), T) for x in ws}
    res[w]["sasrec_only"] = per_user_ndcg(topk(sa, excl), T)
    print(f"window {w} done", flush=True)

print(f"SASRec only on B: {np.nanmean(res['B']['sasrec_only']):.4f}")
for x in ws:
    d = Bench.paired(res["B"][x], res["B"][0.0])
    print(f"w_sasrec={x:.1f} B={np.nanmean(res['B'][x]):.4f} | vs SLIST {d[0]:+.4f}±{d[1]:.4f}", flush=True)
best = max(ws, key=lambda x: np.nanmean(res["B"][x]))
d = Bench.paired(res["A"][best], res["A"][0.0])
print(f"chosen on B (val): w={best}; internal test A: ensemble={np.nanmean(res['A'][best]):.4f} SLIST={np.nanmean(res['A'][0.0]):.4f} diff={d[0]:+.4f}±{d[1]:.4f}", flush=True)
