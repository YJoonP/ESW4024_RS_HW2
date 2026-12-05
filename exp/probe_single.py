"""Single-family probes: A-window NDCG of each member alone (and taste-only RRF), plus full-train submission files for them."""
import numpy as np, pandas as pd, torch
from ev8 import *
from rs.common import seen_mask
d = W("A"); ok = ~torch.isnan(d.idcg)
exF = torch.tensor(seen_mask(tr, U, ni), device=DEV)
P = {"fae3": ("fae3", "full_fae3"), "sasrec": ("sas_rin_t4", "full_sas_rin_t4"), "seqknn": ("m_sknn_d", "full_sknn"),
     "slist": ("sl_lw.5", "full_sl_lw.5"), "ease_neg": ("m_ease_neg", "full_ease_neg"), "vae": ("vae_vae", "full_vae"), "gcn": ("m_gcn_ssm256_ep600", "full_gcn")}
for k, (wa, fu) in P.items():
    print(f"{k:10s} A alone {d.nd(-d.rank(wa))[ok].mean().item():.4f}", flush=True)
taste = sum(0.5 / (60 + d.rank(AB[m])) for m in ("va", "gc", "ea"))
print(f"taste-only RRF A {d.nd(taste)[ok].mean().item():.4f}", flush=True)
for k in ("fae3", "sasrec", "seqknn"):
    s = torch.tensor(np.load(f"cache/{P[k][1]}.npy"), device=DEV).masked_fill(exF, -1e9)
    top = s.topk(20, 1).indices.cpu().numpy()
    pd.DataFrame({"id": te.id, "recommendations": [" ".join(map(str, x)) for x in top]}).to_csv(f"outputs/1_to_submit/probe_{k}.csv", index=False)
    print("wrote probe", k, flush=True)
