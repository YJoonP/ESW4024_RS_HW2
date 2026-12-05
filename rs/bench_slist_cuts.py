import numpy as np
from rs.common import load, Bench
from rs.models import SLIST

tr, te, nu, ni = load()
b = Bench(tr, te, ni)
best = dict(alpha=0.25, tau=10, lam=100)
ref = b.run(lambda: SLIST(nu, ni, **best))
for name, cuts in [("4 cuts 0.5-0.8 (current)", (0.5, 0.6, 0.7, 0.8)),
                   ("9 cuts 0.1-0.9", tuple(np.round(np.arange(0.1, 0.91, 0.1), 2))),
                   ("17 cuts 0.1-0.9", tuple(np.round(np.arange(0.1, 0.91, 0.05), 2)))]:
    r = b.run(lambda: SLIST(nu, ni, cuts=cuts, **best))
    m = {w: np.nanmean(v) for w, v in r.items()}
    d = {w: Bench.paired(r[w], ref[w]) for w in r}
    print(f"{name:26s} A={m['A']:.4f} B={m['B']:.4f} | vs current A={d['A'][0]:+.4f}±{d['A'][1]:.4f} B={d['B'][0]:+.4f}±{d['B'][1]:.4f}", flush=True)
