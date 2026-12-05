"""Do existing members already hold the missing information? Per-user oracle choice among members (upper bound, optimistic)."""
import os
from ev8 import *
AW = os.environ.get("AWS", "A,A2,A3,A4,A5,A6").split(",")
D = load_all(AW)
X28 = ("fp_a,tr_a,dae,fism,srgnn,ngcf,sg_e.1_c.2,ssept_p0.3,conv_b,x_sr,x_gru,x_bert,x_fknn,x_rp3,x_uknn,x_ials,x_recvae,"
       "r_mf,r_like,e_plain,e_like,uknn20,rp3_b3,sl_t2,vae_t3,fae2,neumf,gcn_l1").split(",")
TASTE = ("va", "gc", "ea"); acc = {}
def add(k, v): acc.setdefault(k, []).append(float(v))
for w in AW:
    d = D[w]; ok = ~torch.isnan(d.idcg)
    n = torch.tensor(d.fit.groupby("userId").size().reindex(U).fillna(0).to_numpy(), device=DEV, dtype=torch.float32)[:, None]
    def lenf(m, a):
        f = torch.full_like(n, a)
        if m in TASTE: f = torch.where(n < 20, f * .5, f); f = torch.where(n >= 200, f * 1.5, f)
        return f
    base = sum(lenf(m, W0[m]) / (60 + d.rank(AB[m])) for m in MODELS); nb = d.nd(base)
    per = {}
    for nm in [AB[m] for m in MODELS] + ["slim_l5"] + X28:
        per[nm] = d.nd(-d.rank(nm)); add(f"single {nm}", per[nm][ok].mean())
    P7 = torch.stack([per[AB[m]] for m in MODELS]); PA = torch.stack(list(per.values()))
    add("base ensemble", nb[ok].mean())
    add("oracle best of 7 base members", torch.nan_to_num(P7, nan=0).max(0).values[ok].mean())
    add("oracle best of base ens + 7", torch.maximum(torch.nan_to_num(P7, nan=0).max(0).values, nb)[ok].mean())
    add("oracle best of all 36 members", torch.nan_to_num(PA, nan=0).max(0).values[ok].mean())
    add("oracle best of base ens + 36", torch.maximum(torch.nan_to_num(PA, nan=0).max(0).values, nb)[ok].mean())
    # how often does the base ensemble already match the best member
    add("users where ens >= best of 7", (nb >= torch.nan_to_num(P7, nan=0).max(0).values)[ok].float().mean())
    # union coverage: liked targets hit in top-20 of ANY of the 36 members vs base ensemble top-20
    hitany = torch.zeros_like(d.T, dtype=torch.bool)
    for nm in per: hitany |= (d.rank(nm) <= 20)
    add("liked targets in top20 of ANY member (micro)", (hitany & (d.T > 0)).sum() / (d.T > 0).sum())
    add("liked targets in top20 of base ens (micro)", ((to_rank(base, d.excl) <= 20) & (d.T > 0)).sum() / (d.T > 0).sum())
print("windows", AW)
for k, v in sorted(acc.items(), key=lambda kv: (not kv[0].startswith(("base", "oracle", "users", "liked")), -np.mean(kv[1]))):
    a = np.array(v); print(f"{k:46s} mean {a.mean():.4f} | " + " ".join(f"{x:.4f}" for x in a), flush=True)
print("DIAGDONE", flush=True)
