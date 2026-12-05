import numpy as np
from rs.common import load, Bench, topk, per_user_ndcg, seen_mask
from rs.extra import FutureAE
from rs.vae import MultVAE
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r
def z(s, excl):
    s = np.where(excl, np.nan, s); return np.nan_to_num((s - np.nanmean(s, 1, keepdims=True)) / np.nanstd(s, 1, keepdims=True), nan=-1e9)
N = 10; res = {}
wins = dict(b.windows); wins["full"] = (tr, None)
for w, (fit, v) in wins.items():
    dev = "cuda:1" if w == "B" else "cuda:0"; excl = b.excl[w] if w != "full" else seen_mask(tr, b.users, ni)
    fa = sum(z(FutureAE(nu, ni, seed=s, device=dev).fit(fit).score(b.users), excl) for s in range(N))
    fm = sum(z(FutureAE(nu, ni, seed=s, device=dev, min_cut=0.1).fit(fit).score(b.users), excl) for s in range(N))
    va = sum(z(MultVAE(nu, ni, seed=s, device=dev).fit(fit).score(b.users), excl) for s in range(N))
    tag = "full_" if w == "full" else ""; suf = "" if w == "full" else f"_{w}"
    np.save(f"cache/{tag}fae10{suf}.npy", fa.astype(np.float32)); np.save(f"cache/{tag}faemc10{suf}.npy", fm.astype(np.float32)); np.save(f"cache/{tag}vae10{suf}.npy", va.astype(np.float32))
    print("done", w, flush=True)
    if w == "full": continue
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    R = {n: ranks(np.load(f"cache/{f}_{w}.npy"), excl) for n, f in dict(sl="sl_lw.5", sa="sas_rin_t4", va="vae_vae", gc="m_gcn_ssm256_ep600", ea="m_ease_neg", fa="fae3", sk="m_sknn_d", sk3="m_sknn_neg0.5_t3").items()}
    R.update(fa10=ranks(fa, excl), fm10=ranks(fm, excl), va10=ranks(va, excl), fb=ranks(fa + fm, excl))
    Wt = dict(sl=1, sa=1, va=.5, gc=.5, ea=.5, fa=1, sk=.5)
    def mix(**sw):
        return sum(wt / (60 + R[sw.get(k, k)]) for k, wt in Wt.items())
    C = {"base": mix(), "fae10": mix(fa="fa10"), "faemc10": mix(fa="fm10"), "fae+mc 20": mix(fa="fb"), "vae10": mix(va="va10"), "fae10+vae10": mix(fa="fa10", va="va10"),
         "fae+mc20+vae10": mix(fa="fb", va="va10"), "fae+mc20+vae10+sknn3": mix(fa="fb", va="va10", sk="sk3"), "fae10 & mc10 both (w1 each)": mix(fa="fa10") + 1 / (60 + R["fm10"])}
    for n, s in C.items(): res[w, n] = per_user_ndcg(topk(s, excl), T)
    for n in ("fa10", "fm10", "va10", "fb"): res[w, "alone " + n] = per_user_ndcg(topk(-R[n], excl), T)
for n in dict.fromkeys(k[1] for k in res):
    dB, dA = Bench.paired(res["B", n], res["B", "base"]), Bench.paired(res["A", n], res["A", "base"])
    print(f"{n:30s} B={np.nanmean(res['B', n]):.4f} ({dB[0]:+.4f}±{dB[1]:.4f}) A={np.nanmean(res['A', n]):.4f} ({dA[0]:+.4f}±{dA[1]:.4f})", flush=True)
