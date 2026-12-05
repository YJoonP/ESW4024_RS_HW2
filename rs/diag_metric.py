import numpy as np, itertools
from rs.common import load, split, seen_mask, topk
from rs.models import EASE, SLIST, Popularity
from rs.neural import NeuMF

tr, te, nu, ni = load()
U = te.userId.to_numpy()
fit, val = split(tr, U, mode="last", frac=0.2)
excl = seen_mask(fit, U, ni)
cuts = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2))
models = {
    "EASE": (lambda: EASE(nu, ni, lam=200), 0.11637),
    "EASE+tau": (lambda: EASE(nu, ni, lam=200, tau=10), 0.12411),
    "NeuMF": (lambda: NeuMF(nu, ni, dim=32, epochs=40, n_neg=4, device="cuda:0"), 0.09489),
    "SLIST": (lambda: SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.25), 0.13189),
    "SLIST_t3.5": (lambda: SLIST(nu, ni, alpha=0.25, tau=10, lam=100, cuts=cuts, horizon=0.25, target_min_rating=3.5), 0.13315),
}
recs = {n: topk(f().fit(fit).score(U), excl) for n, (f, _) in models.items()}
pub = np.array([p for _, p in models.values()])
np.save("cache/diag_recs.npy", np.stack(list(recs.values())))
warm = set(fit.movieId)
disc = 1.0 / np.log2(np.arange(2, 22))
vg = {u: dict(zip(g.movieId, g.rating)) for u, g in val.groupby("userId")}
rows = []
for thr, idcg, gain, cold, empty in itertools.product((0.5, 3.0, 3.5, 4.0, 4.5, 5.0), ("min", "k20", "none"), ("bin", "rating"), ("keep", "drop"), ("skip", "zero")):
    out = []
    for n, R in recs.items():
        vals = []
        for u, r in zip(U, R):
            t = {i: (x if gain == "rating" else 1.0) for i, x in vg.get(u, {}).items() if x >= thr and (cold == "keep" or i in warm)}
            if not t:
                if empty == "zero": vals.append(0.0)
                continue
            dcg = sum(disc[k] * t[i] for k, i in enumerate(r) if i in t)
            if idcg == "min": d = (np.sort(list(t.values()))[::-1][:20] * disc[:min(len(t), 20)]).sum()
            elif idcg == "k20": d = disc.sum() * (max(t.values()) if gain == "rating" else 1.0)
            else: d = 1.0
            vals.append(dcg / d)
        out.append(np.mean(vals))
    out = np.array(out)
    scale = (out * pub).sum() / (out * out).sum()
    err = np.sqrt(np.mean((out / pub - 1) ** 2)); rel = np.sqrt(np.mean((scale * out / pub - 1) ** 2))
    rows.append((rel, err, thr, idcg, gain, cold, empty, out))
print("public:", dict(zip(recs, pub)))
print("--- best by absolute match")
for r in sorted(rows, key=lambda r: r[1])[:12]:
    print(f"abs_err={r[1]:.3f} shape_err={r[0]:.3f} thr={r[2]} idcg={r[3]} gain={r[4]} cold={r[5]} empty={r[6]} | " + " ".join(f"{x:.4f}" for x in r[7]))
print("--- best by shape (ratios between models)")
for r in sorted(rows, key=lambda r: r[0])[:12]:
    print(f"abs_err={r[1]:.3f} shape_err={r[0]:.3f} thr={r[2]} idcg={r[3]} gain={r[4]} cold={r[5]} empty={r[6]} | " + " ".join(f"{x:.4f}" for x in r[7]))
print("--- reference (ours)")
for r in rows:
    if r[3:7] == ("min", "bin", "keep", "skip"):
        print(f"abs_err={r[1]:.3f} shape_err={r[0]:.3f} thr={r[2]} | " + " ".join(f"{x:.4f}" for x in r[7]))
