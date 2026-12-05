import sys, time
import numpy as np, pandas as pd
from rs.common import load, Bench
k, dev = int(sys.argv[1]), sys.argv[2]
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
src = b.windows["B"][0].sort_values(["userId", "time_idx"])
rng = np.random.default_rng(100 + k)
keep, hold = [], []
for u, g in src.groupby("userId"):
    n = len(g); p = max(5, int(round(rng.uniform(0.45, 0.8) * n))); h = max(1, int(round(p * rng.uniform(0.12, 0.4))))
    keep.append(g.iloc[:p]); hold.append(g.iloc[p:p + h])
fit, val = pd.concat(keep).reset_index(drop=True), pd.concat(hold).reset_index(drop=True)
fit.to_pickle(f"cache/stk_fit_C{k}.pkl"); val.to_pickle(f"cache/stk_val_C{k}.pkl")
U = b.users
from rs.models import SLIST, EASE
from rs.neural import SASRec
from rs.vae import MultVAE
from rs.gcn import LightGCN
from rs.extra import FutureAE, SeqKNN
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
F = {"sl": lambda: SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11, low_w=0.5, device=dev),
     "ea": lambda: EASE(nu, ni, lam=100, min_rating=4.0),
     "sk": lambda: SeqKNN(nu, ni, device=dev),
     "fa": lambda: FutureAE(nu, ni, device=dev),
     "va": lambda: MultVAE(nu, ni, device=dev),
     "gc": lambda: LightGCN(nu, ni, device=dev, epochs=600, loss="ssm", n_neg=256),
     "sa": lambda: SASRec(nu, ni, device=dev, epochs=1100, lr=0.003, dropout=0.3, horizon=5, use_rating=True, target_min_rating=4.0)}
for m, f in F.items():
    t = time.time(); np.save(f"cache/stk_{m}_C{k}.npy", f().fit(fit).score(U).astype(np.float32)); print(k, m, round(time.time() - t), "s", flush=True)
