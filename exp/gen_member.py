"""Generic member generator. argv: name kind json_kwargs windows(comma; A,B,A2..,C1..,full) [seeds comma]
Saves raw (z-scored per user, seen = -1e9) scores to cache/{name}_{w}.npy or cache/full_{name}.npy."""
import os, sys, json, time
import numpy as np, pandas as pd, torch
from rs.common import load, Bench, seen_mask
name, kind, kw, wins = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4].split(",")
seeds = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0]
dev = os.environ.get("DEV", "cuda:0")
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
def build(kind, kw):
    if kind == "conv":
        from rs.convrec import ConvRec; return ConvRec(nu, ni, device=dev, **kw)
    if kind == "sas":
        from rs.neural import SASRec; return SASRec(nu, ni, device=dev, **kw)
    if kind == "simgcl":
        from rs.simgcl import SimGCL; return SimGCL(nu, ni, device=dev, **kw)
    if kind == "fpmc":
        from rs.fpmc import FPMC; return FPMC(nu, ni, device=dev, **kw)
    if kind == "ssept":
        from rs.ssept import SSEPT; return SSEPT(nu, ni, device=dev, **kw)
    if kind in ("dae", "slim", "fism"):
        import rs.lecmodels as LM; return dict(dae=LM.MultDAE, slim=LM.SLIM, fism=LM.FISM)[kind](nu, ni, device=dev, **kw)
    if kind == "ngcf":
        from rs.ngcf import NGCF; return NGCF(nu, ni, device=dev, **kw)
    if kind == "srgnn":
        from rs.srgnn import SRGNN; return SRGNN(nu, ni, device=dev, **kw)
    if kind.startswith("py:"):
        import importlib; mod, cls = kind[3:].rsplit(".", 1)
        C = getattr(importlib.import_module(mod), cls)
        try: return C(nu, ni, device=dev, **kw)
        except TypeError: return C(nu, ni, **{k: v for k, v in kw.items() if k != "seed"})
    raise ValueError(kind)
for w in wins:
    if w == "full": fit, U = tr, te.userId.to_numpy()
    elif w in ("A", "B"): fit, U = b.windows[w][0], b.users
    else: fit, U = pd.read_pickle(f"cache/stk_fit_{w}.pkl"), b.users
    excl = seen_mask(fit, U, ni); out = []
    for sd in seeds:
        t = time.time()
        s = build(kind, dict(kw, seed=sd)).fit(fit).score(U).astype(np.float64)
        s = np.where(excl, np.nan, s)
        out.append((s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9))
        print(name, w, "seed", sd, round(time.time() - t), "s", flush=True)
        torch.cuda.empty_cache()
    np.save(f"cache/full_{name}.npy" if w == "full" else f"cache/{name}_{w}.npy", np.nan_to_num(np.mean(out, 0), nan=-1e9).astype(np.float32))
print("done", name, flush=True)
