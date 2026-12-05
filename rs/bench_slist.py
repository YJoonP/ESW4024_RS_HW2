import numpy as np
from rs.common import load, Bench
from rs.models import EASE, SLIST

tr, te, nu, ni = load()
b = Bench(tr, te, ni)
base = b.run(lambda: EASE(nu, ni, lam=200, tau=10))


def report(name, kw):
    r = b.run(lambda: SLIST(nu, ni, **kw))
    m = {w: np.nanmean(v) for w, v in r.items()}
    d = {w: Bench.paired(r[w], base[w]) for w in r}
    print(f"{name:28s} A={m['A']:.4f} B={m['B']:.4f} avg={(m['A']+m['B'])/2:.4f} | vs EASE+tau  A={d['A'][0]:+.4f}±{d['A'][1]:.4f}  B={d['B'][0]:+.4f}±{d['B'][1]:.4f}", flush=True)
    return (m["A"] + m["B"]) / 2


best = dict(lam=200, alpha=0.5, tau=10)
for key, grid in [("alpha", [0.0, 0.25, 0.5, 0.75]), ("tau", [5, 10, 20, 40]), ("lam", [100, 200, 500, 1000])]:
    scores = {}
    for v in grid:
        kw = dict(best, **{key: v})
        scores[v] = report(f"{key}={v} " + str({k: kw[k] for k in kw if k != key}), kw)
    best[key] = max(scores, key=scores.get)
    print(f"-> {key}={best[key]}", flush=True)
print("BEST", best, flush=True)
