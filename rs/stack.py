import sys
import numpy as np, pandas as pd
import lightgbm as lgb
from rs.common import load, Bench, per_user_ndcg, seen_mask

MODELS = ("sl", "sa", "va", "gc", "ea", "fa", "sk")
W = dict(sl=1.0, sa=1.0, va=0.5, gc=0.5, ea=0.5, fa=1.0, sk=0.5)
AB = dict(sl="sl_lw.5", sa="sas_rin_t4", va="vae_vae", gc="m_gcn_ssm256_ep600", ea="m_ease_liked_l100", fa="fae3", sk="m_sknn_d")
TOP = 150


def zs(s, excl):
    s = np.where(excl, np.nan, s.astype(np.float64))
    return np.nan_to_num((s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9), nan=-1e9)


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


def features(S, fit, users, excl, ni):
    R = {m: ranks(S[m], excl) for m in MODELS}
    Z = {m: zs(S[m], excl) for m in MODELS}
    rrf = sum(W[m] / (60 + R[m]) for m in MODELS)
    cand = np.argsort(-np.where(excl, -np.inf, rrf), 1)[:, :TOP]
    rows = np.arange(len(users))[:, None]
    pop = np.bincount(fit.movieId, minlength=ni).astype(float)
    liked = np.bincount(fit.movieId, weights=(fit.rating >= 4).astype(float), minlength=ni)
    mu = (fit.rating >= 4).mean()
    rel = fit.time_idx / fit.groupby("userId").time_idx.transform("max").clip(lower=1)
    relpos = np.bincount(fit.movieId, weights=rel, minlength=ni) / np.maximum(pop, 1)
    ug = fit.groupby("userId").rating.agg(["size", "mean"]).reindex(users)
    ul = fit.assign(l=fit.rating >= 4).groupby("userId").l.mean().reindex(users)
    F = {}
    for m in MODELS:
        F[f"lr_{m}"] = np.log(R[m][rows, cand])
        zc = Z[m][rows, cand]; F[f"zt_{m}"] = zc - zc.max(1, keepdims=True)
    allr = np.stack([R[m][rows, cand] for m in MODELS])
    F["rrf"] = rrf[rows, cand] / rrf[rows, cand][:, :1]; F["lr_rrf"] = np.log(np.arange(1, TOP + 1))[None, :].repeat(len(users), 0)
    F["min_lr"] = np.log(allr.min(0)); F["max_lr"] = np.log(allr.max(0)); F["n_top20"] = (allr <= 20).sum(0); F["n_top100"] = (allr <= 100).sum(0)
    F["seq_minus_taste"] = (F["lr_sl"] + F["lr_sa"] + F["lr_fa"] + F["lr_sk"]) / 4 - (F["lr_va"] + F["lr_gc"] + F["lr_ea"]) / 3
    F["i_pop"] = (np.log1p(pop) - np.log1p(pop).max())[cand]; F["i_poprank"] = (np.argsort(np.argsort(-pop)) / ni)[cand]
    F["i_like"] = ((liked + 5 * mu) / (pop + 5))[cand]; F["i_relpos"] = relpos[cand]
    F["u_n"] = np.log(ug["size"].to_numpy())[:, None].repeat(TOP, 1); F["u_like"] = ul.to_numpy()[:, None].repeat(TOP, 1)
    names = list(F)
    return np.stack([F[n].reshape(-1) for n in names], 1).astype(np.float32), cand, names


def load_window(b, w, ni):
    if w in ("A", "B"):
        fit, val = b.windows[w]; S = {m: np.load(f"cache/{AB[m]}_{w}.npy") for m in MODELS}
    else:
        fit, val = pd.read_pickle(f"cache/stk_fit_{w}.pkl"), pd.read_pickle(f"cache/stk_val_{w}.pkl"); S = {m: np.load(f"cache/stk_{m}_{w}.npy") for m in MODELS}
    excl = seen_mask(fit, b.users, ni)
    g = val[val.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
    X, cand, names = features(S, fit, b.users, excl, ni)
    y = np.array([[i in t for i in c] for c, t in zip(cand, T)], dtype=np.float32).reshape(-1)
    ok = np.array([bool(t) for t in T])
    return dict(X=X, y=y, cand=cand, T=T, ok=ok, names=names)


PARAMS = dict(objective="lambdarank", lambdarank_truncation_level=30, num_leaves=7, min_data_in_leaf=300, learning_rate=0.03,
              feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=1, lambda_l2=30.0, verbose=-1, seed=0, num_threads=16)


def train(Ds, rounds=400, params=PARAMS):
    X = np.concatenate([d["X"].reshape(len(d["cand"]), TOP, -1)[d["ok"]].reshape(-1, d["X"].shape[1]) for d in Ds])
    y = np.concatenate([d["y"].reshape(-1, TOP)[d["ok"]].reshape(-1) for d in Ds])
    return lgb.train(params, lgb.Dataset(X, y, group=[TOP] * (len(y) // TOP), feature_name=Ds[0]["names"]), num_boost_round=rounds)


def rerank(m, d, it=None, mix=0.0):
    p = m.predict(d["X"], num_iteration=it).reshape(d["cand"].shape)
    if mix:
        pr = np.argsort(np.argsort(-p, 1), 1) + 1
        p = 1 / (30 + pr) + mix / (30 + np.arange(1, TOP + 1))[None, :]
    return np.take_along_axis(d["cand"], np.argsort(-p, 1)[:, :20], 1)


if __name__ == "__main__":
    tr, te, nu, ni = load()
    b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
    Cs = sys.argv[1].split(",")
    D = {w: load_window(b, w, ni) for w in ["A", "B"] + Cs}
    for w, d in D.items():
        print(w, d["X"].shape, "pos", int(d["y"].sum()), "users ok", int(d["ok"].sum()), "RRF", np.nanmean(per_user_ndcg(d["cand"][:, :20], d["T"])).round(4), flush=True)
    for trn, tst in ((Cs, "B"), (Cs, "A"), (Cs + ["B"], "A"), (Cs + ["A"], "B")):
        m = train([D[w] for w in trn], 600); d = D[tst]; base = per_user_ndcg(d["cand"][:, :20], d["T"]); out = []
        for it in (100, 200, 400, 600):
            for mix in (0, 1):
                r = per_user_ndcg(rerank(m, d, it, mix), d["T"]); dd = Bench.paired(r, base)
                out.append(f"it{it}{'+rrf' if mix else ''}: {np.nanmean(r):.4f} ({dd[0]:+.4f}±{dd[1]:.4f})")
        print(f"train {'+'.join(trn)} -> {tst}: base {np.nanmean(base):.4f} | " + " | ".join(out), flush=True)
        g = m.feature_importance("gain"); print("   top:", ", ".join(f"{n} {v / g.sum():.2f}" for v, n in sorted(zip(g, d["names"]), reverse=True)[:10]))
