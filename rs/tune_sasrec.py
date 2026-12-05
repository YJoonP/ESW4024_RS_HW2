import json, sys, time
from rs.common import load, ndcg_at_k, seen_mask, split, topk
from rs.neural import SASRec

train, test, n_users, n_items = load()
users = test.userId.to_numpy()
fit_df, val_df = split(train, users, mode="last")
excl = seen_mask(fit_df, users, n_items)
tgt = val_df.groupby("userId").movieId.apply(set)
targets = [tgt.get(u, set()) for u in users]

dev, every = sys.argv[1], int(sys.argv[2])
configs = [json.loads(c) for c in sys.argv[3:]]

for kw in configs:
    t0, curve = time.time(), []

    def cb(m, ep):
        if ep % every == 0:
            v = ndcg_at_k(topk(m.score(users), excl), targets)
            curve.append((ep, v))
            print(f"  {kw} ep={ep} val={v:.4f} ({time.time()-t0:.0f}s)", flush=True)

    SASRec(n_users, n_items, device=dev, on_epoch=cb, **kw).fit(fit_df)
    ep, v = max(curve, key=lambda x: x[1])
    print(f"RESULT {json.dumps(kw)} best_ep={ep} val={v:.4f}", flush=True)
