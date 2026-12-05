import numpy as np
from rs.common import load, Bench
from rs.models import EASE, SLIST

tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
base = b.run(lambda: EASE(nu, ni, lam=200, tau=10))
print(f"{'EASE+tau':30s} A={np.nanmean(base['A']):.4f} B={np.nanmean(base['B']):.4f}", flush=True)
for name, kw in [("SLIST horizon=0.11", dict(horizon=0.11)),
                 ("SLIST horizon=0.25", dict(horizon=0.25)),
                 ("SLIST horizon=0.43", dict(horizon=0.43)),
                 ("SLIST horizon=0.25 alpha=0.4", dict(horizon=0.25, alpha=0.4))]:
    kw = dict(dict(alpha=0.25, tau=10, lam=100, cuts=cuts), **kw)
    r = b.run(lambda: SLIST(nu, ni, **kw))
    d = {w: Bench.paired(r[w], base[w]) for w in r}
    print(f"{name:30s} A={np.nanmean(r['A']):.4f} B={np.nanmean(r['B']):.4f} | vs EASE+tau A={d['A'][0]:+.4f}±{d['A'][1]:.4f} B={d['B'][0]:+.4f}±{d['B'][1]:.4f}", flush=True)
