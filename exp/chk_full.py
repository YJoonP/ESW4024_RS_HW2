"""Sanity of full-train member caches: shape, and per-user top-20 overlap between full-train scores and window-A scores (same users)."""
import numpy as np, torch, os
from ev8 import *
X28 = ("fp_a,tr_a,dae,fism,srgnn,ngcf,sg_e.1_c.2,ssept_p0.3,conv_b,x_sr,x_gru,x_bert,x_fknn,x_rp3,x_uknn,x_ials,x_recvae,"
       "r_mf,r_like,e_plain,e_like,uknn20,rp3_b3,sl_t2,vae_t3,fae2,neumf,gcn_l1").split(",")
FULLN = dict(sl="sl_lw.5", sa="sas_rin_t4", va="vae", gc="gcn", ea="ease_neg", fa="fae3", sk="sknn", slim_l5="slim_l5")
from rs.common import seen_mask
dA = W("A"); exA = dA.excl
exF = torch.tensor(seen_mask(tr, U, ni), device=DEV)
assert (te.userId.to_numpy() == U).all()
names = [(m, AB[m], FULLN[m]) for m in MODELS] + [("slim_l5", "slim_l5", "slim_l5")] + [(x, x, x) for x in X28]
for key, wn, fn in names:
    a = np.load(path(wn, "A")); f = np.load(f"cache/full_{fn}.npy")
    ta = torch.tensor(a, device=DEV).masked_fill(exA, -1e9).topk(20, 1).indices
    tf = torch.tensor(f, device=DEV).masked_fill(exF, -1e9).topk(20, 1).indices
    ov = np.mean([len(set(x.tolist()) & set(y.tolist())) for x, y in zip(ta.cpu(), tf.cpu())])
    # shuffled-user baseline overlap
    sh = np.mean([len(set(x.tolist()) & set(y.tolist())) for x, y in zip(ta.cpu(), tf.cpu().roll(1, 0))])
    print(f"{key:14s} A {a.shape} full {f.shape} | top20 overlap same user {ov:5.2f}  shifted user {sh:5.2f}  nan {np.isnan(f).mean():.3f}", flush=True)
