import numpy as np
from rs.common import load, Bench
from rs.models import SLIST

tr, te, nu, ni = load()
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
benches = {"var10-30": Bench(tr, te, ni, frac_range=(0.1, 0.3)), "fixed20": Bench(tr, te, ni)}
for bn, b in benches.items():
    ref = b.run(lambda: SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.25))
    for h in [0.05, 0.11, 5, 10, 20]:
        r = b.run(lambda: SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=h))
        d = {w: Bench.paired(r[w], ref[w]) for w in r}
        print(f"[{bn}] horizon={h:<5} A={np.nanmean(r['A']):.4f} B={np.nanmean(r['B']):.4f} | vs h=0.25 A={d['A'][0]:+.4f}±{d['A'][1]:.4f} B={d['B'][0]:+.4f}±{d['B'][1]:.4f}", flush=True)
