"""SASRec (ensemble config) scored by averaging next-item distributions over the last k positions.
argv: windows(comma). Saves cache/sastta_{tag}_{w}.npy (log of averaged probability)."""
import os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from rs.common import load, Bench
from rs.neural import SASRec
dev = os.environ.get("DEV", "cuda:0")
tr, te, nu, ni = load(); b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
VARS = {"k1": (1, 1.0), "k3d.7": (3, 0.7), "k5d.7": (5, 0.7), "k5d1": (5, 1.0), "k10d.8": (10, 0.8)}
for w in sys.argv[1].split(","):
    if w == "full": fit, U = tr, te.userId.to_numpy()
    elif w in ("A", "B"): fit, U = b.windows[w][0], b.users
    else: fit, U = pd.read_pickle(f"cache/stk_fit_{w}.pkl"), b.users
    t = time.time()
    m = SASRec(nu, ni, device=dev, epochs=1100, lr=0.003, dropout=0.3, horizon=5, use_rating=True, target_min_rating=4.0).fit(fit)
    m.net.eval()
    with torch.no_grad():
        seq = torch.as_tensor(np.stack([m._pad(m.hist.get(u, np.zeros(0, dtype=np.int64))) for u in U]), device=dev)
        rat = torch.as_tensor(np.stack([m._pad(np.where(m.rats[u] >= m.like_thr, 2, 1)) if u in m.rats else np.zeros(m.max_len, dtype=np.int64) for u in U]), device=dev)
        H = torch.cat([m.net(seq[s:s + 128], rat[s:s + 128])[:, -10:] for s in range(0, len(U), 128)])  # [U, 10, d]
        n = torch.as_tensor([len(m.hist.get(u, [])) for u in U], device=dev)
        for tag, (k, dec) in VARS.items():
            P = 0; Z = 0
            for j in range(k):
                wj = dec ** j * (n > j).float()[:, None]
                P = P + wj * F.softmax(m.net.logits(H[:, -1 - j]), -1); Z = Z + wj
            S = torch.log(P / Z.clamp(min=1e-9) + 1e-12).cpu().numpy().astype(np.float32)
            np.save(f"cache/full_sastta_{tag}.npy" if w == "full" else f"cache/sastta_{tag}_{w}.npy", S)
    print(w, round(time.time() - t), "s", flush=True)
    del m; torch.cuda.empty_cache()
print("done", flush=True)
