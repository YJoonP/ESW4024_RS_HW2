import sys
import numpy as np, pandas as pd
import lightgbm as lgb
from pathlib import Path
from rs.common import load, Bench, per_user_ndcg, seen_mask

MODELS = ("sl", "sa", "va", "gc", "ea")
W = dict(sl=1.0, sa=1.0, va=0.5, gc=0.5, ea=0.5)
TOP = int(sys.argv[1]) if len(sys.argv) > 1 else 200


def zs(s, excl):
    s = np.where(excl, np.nan, s.astype(np.float64))
    return np.nan_to_num((s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9), nan=-1e9)


def ranks(s, excl):
    s = np.where(excl, -np.inf, s); r = np.empty(s.shape)
    r[np.arange(len(s))[:, None], np.argsort(-s, 1)] = np.arange(1, s.shape[1] + 1)
    return r


def features(S, fit, users, excl, ni):
    Z = {m: zs(S[m], excl) for m in MODELS}
    R = {m: ranks(Z[m], excl) for m in MODELS}
    rrf = sum(W[m] / (60 + R[m]) for m in MODELS)
    cand = np.argsort(-np.where(excl, -np.inf, rrf), 1)[:, :TOP]
    rows = np.arange(len(users))[:, None]
    pop = np.bincount(fit.movieId, minlength=ni).astype(float)
    liked = np.bincount(fit.movieId, weights=(fit.rating >= 4).astype(float), minlength=ni)
    mu = (fit.rating >= 4).mean()
    rel = fit.time_idx / fit.groupby("userId").time_idx.transform("max").clip(lower=1)
    relpos = np.bincount(fit.movieId, weights=rel, minlength=ni) / np.maximum(pop, 1)
    mr = np.bincount(fit.movieId, weights=fit.rating, minlength=ni) / np.maximum(pop, 1)
    ug = fit.groupby("userId").rating.agg(["size", "mean"]).reindex(users)
    ul = fit.assign(l=fit.rating >= 4).groupby("userId").l.mean().reindex(users)
    F = {}
    for m in MODELS:
        F[f"z_{m}"] = Z[m][rows, cand]; F[f"lr_{m}"] = np.log(R[m][rows, cand])
    allr = np.stack([R[m][rows, cand] for m in MODELS])
    F["rrf"] = rrf[rows, cand]; F["lr_rrf"] = np.log(np.arange(1, TOP + 1))[None, :].repeat(len(users), 0)
    F["min_lr"] = np.log(allr.min(0)); F["max_lr"] = np.log(allr.max(0)); F["n_top20"] = (allr <= 20).sum(0); F["n_top100"] = (allr <= 100).sum(0)
    F["seq_minus_taste"] = (F["z_sl"] + F["z_sa"]) / 2 - (F["z_va"] + F["z_gc"] + F["z_ea"]) / 3
    F["i_pop"] = np.log1p(pop)[cand]; F["i_like"] = ((liked + 5 * mu) / (pop + 5))[cand]; F["i_relpos"] = relpos[cand]; F["i_mr"] = mr[cand]
    F["u_n"] = np.log(ug["size"].to_numpy())[:, None].repeat(TOP, 1); F["u_mean"] = ug["mean"].to_numpy()[:, None].repeat(TOP, 1)
    F["u_like"] = ul.to_numpy()[:, None].repeat(TOP, 1)
    names = list(F)
    X = np.stack([F[n].reshape(-1) for n in names], 1).astype(np.float32)
    return X, cand, names


def window_scores(b, w, nu, ni):
    from rs.models import SLIST
    fit = b.windows[w][0]; excl = b.excl[w]
    f = Path(f"cache/sl_lw.5_{w}.npy")
    if not f.exists():
        cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
        np.save(f, SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.11, low_w=0.5, device="cuda:1").fit(fit).score(b.users))
    return dict(sl=np.load(f), sa=np.load(f"cache/sas_rin_t4_{w}.npy"), va=np.load(f"cache/vae_vae_{w}.npy"),
                gc=np.load(f"cache/m_gcn_ssm256_ep600_{w}.npy"), ea=np.load(f"cache/m_ease_liked_l100_{w}.npy"))


PARAMS = dict(objective="lambdarank", lambdarank_truncation_level=40, num_leaves=7, min_data_in_leaf=200, learning_rate=0.03,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, verbose=-1, seed=0, num_threads=16)


def apply(model, X, cand, n_iter=None):
    p = model.predict(X, num_iteration=n_iter).reshape(cand.shape)
    return np.take_along_axis(cand, np.argsort(-p, 1)[:, :20], 1)


if __name__ == "__main__":
    tr, te, nu, ni = load()
    b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
    D = {}
    for w, (fit, v) in b.windows.items():
        g = v[v.rating >= 4].groupby("userId").movieId.apply(set); T = [g.get(u, set()) for u in b.users]
        X, cand, names = features(window_scores(b, w, nu, ni), fit, b.users, b.excl[w], ni)
        y = np.array([[i in t for i in c] for c, t in zip(cand, T)], dtype=np.float32).reshape(-1)
        D[w] = (X, y, cand, T)
        print(w, X.shape, "positives", int(y.sum()), "base RRF", np.nanmean(per_user_ndcg(cand[:, :20], T)).round(4), flush=True)
    for a, c in (("B", "A"), ("A", "B")):
        X, y, cand, T = D[a]; Xt, yt, candt, Tt = D[c]
        ds = lgb.Dataset(X, y, group=[TOP] * len(cand), feature_name=names)
        m = lgb.train(PARAMS, ds, num_boost_round=600)
        base = per_user_ndcg(candt[:, :20], Tt)
        out = []
        for it in (50, 100, 200, 300, 400, 600):
            r = per_user_ndcg(apply(m, Xt, candt, it), Tt); d = Bench.paired(r, base)
            out.append(f"it{it}: {np.nanmean(r):.4f} ({d[0]:+.4f}±{d[1]:.4f})")
        print(f"train {a} -> test {c}: base {np.nanmean(base):.4f} | " + " | ".join(out), flush=True)
        imp = sorted(zip(m.feature_importance("gain"), names), reverse=True)[:10]
        print("   top features:", ", ".join(f"{n} {g / sum(m.feature_importance('gain')):.2f}" for g, n in imp))
