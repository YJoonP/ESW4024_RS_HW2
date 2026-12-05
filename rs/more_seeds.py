import numpy as np
from rs.common import load, seen_mask
from rs.neural import SASRec
tr, te, nu, ni = load()
U = te.userId.to_numpy(); excl = seen_mask(tr, U, ni)
out = []
for seed in range(3, 10):
    s = SASRec(nu, ni, device="cuda:0", seed=seed, epochs=1100, lr=0.003, dropout=0.3, horizon=5, use_rating=True, target_min_rating=4.0).fit(tr).score(U).astype(np.float64)
    s = np.where(excl, np.nan, s)
    out.append(np.nan_to_num((s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9), nan=-1e9))
    np.save("cache/full_sas_rin_t4_s3to9.npy", np.mean(out, 0).astype(np.float32))
    print("seed", seed, "done", flush=True)
