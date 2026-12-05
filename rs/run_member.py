import sys, json, time
import numpy as np
from rs.common import load, Bench


def build(kind, nu, ni, dev, kw):
    if kind == "sasw":
        from rs.sasw import SASRecW; return SASRecW(nu, ni, device=dev, **kw)
    if kind == "sas":
        from rs.neural import SASRec; return SASRec(nu, ni, device=dev, **kw)
    if kind == "recvae":
        from rs.recvae import RecVAE; return RecVAE(nu, ni, device=dev, **kw)
    if kind == "bert":
        from rs.neural import BERT4Rec; return BERT4Rec(nu, ni, device=dev, **kw)
    if kind == "vae":
        from rs.vae import MultVAE; return MultVAE(nu, ni, device=dev, **kw)
    if kind == "gcn":
        from rs.gcn import LightGCN; return LightGCN(nu, ni, device=dev, **kw)
    if kind == "fae":
        from rs.extra import FutureAE; return FutureAE(nu, ni, device=dev, **kw)
    raise ValueError(kind)


if __name__ == "__main__":
    name, kind, kw, w, dev = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4], sys.argv[5]
    seeds = [int(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else [0, 1, 2]
    tr, te, nu, ni = load()
    if w == "full":
        fit, U = tr, te.userId.to_numpy()
        from rs.common import seen_mask; excl = seen_mask(tr, U, ni)
    elif w.startswith("C"):
        import pandas as pd; from rs.common import seen_mask
        b = Bench(tr, te, ni, frac_range=(0.1, 0.3)); U = b.users
        fit = pd.read_pickle(f"cache/stk_fit_{w}.pkl"); excl = seen_mask(fit, U, ni)
    else:
        b = Bench(tr, te, ni, frac_range=(0.1, 0.3)); fit, excl, U = b.windows[w][0], b.excl[w], b.users
    out = []
    for sd in seeds:
        t = time.time()
        s = build(kind, nu, ni, dev, dict(kw, seed=sd)).fit(fit).score(U).astype(np.float64)
        s = np.where(excl, np.nan, s)
        out.append((s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9))
        print(name, w, "seed", sd, round(time.time() - t), "s", flush=True)
    np.save(f"cache/{name}_{w}.npy" if w != "full" else f"cache/full_{name}.npy", np.nan_to_num(np.mean(out, 0), nan=-1e9).astype(np.float32))
    print("done", name, w, flush=True)
