import json, sys
import numpy as np
from pathlib import Path
from rs.common import load, Bench
from rs.neural import SASRec

name, kw, w, dev = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], sys.argv[4]
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
fit, excl = b.windows[w][0], b.excl[w]
base = dict(epochs=1100, lr=0.003, dropout=0.3, horizon=5)
out = []
for seed in ([int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else (0, 1, 2)):
    s = SASRec(nu, ni, device=dev, seed=seed, **dict(base, **kw)).fit(fit).score(b.users).astype(np.float64)
    s = np.where(excl, np.nan, s)
    out.append((s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9))
np.save(Path(__file__).resolve().parent.parent / "cache" / f"sas_{name}_{w}.npy", np.nan_to_num(np.mean(out, 0), nan=-1e9).astype(np.float32))
print("done", name, w, flush=True)
