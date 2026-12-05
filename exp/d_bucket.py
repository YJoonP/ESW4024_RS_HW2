from ev8 import *
D = load_all()
EDG = [0, 20, 40, 80, 200, 10000]
print("bucket by fit length; cells = mean NDCG (users)")
for w in WIN:
    d = D[w]; n = d.fit.groupby("userId").size().reindex(U).to_numpy()
    b = np.digitize(n, EDG[1:-1])
    res = {"ens": d.nd(d.rrf()).cpu().numpy()}
    for m in MODELS: res[m] = d.nd(-d.rank(AB[m])).cpu().numpy()
    line = []
    for k in range(len(EDG) - 1):
        sel = (b == k)
        cells = {m: np.nanmean(v[sel]) for m, v in res.items()}
        best = max(MODELS, key=lambda m: cells[m])
        line.append(f"[{EDG[k]}-{EDG[k+1]}) n={sel.sum()} ens {cells['ens']:.3f} best {best} {cells[best]:.3f} | " + " ".join(f"{m}{cells[m]:.3f}" for m in MODELS))
    print(w); print("\n".join("   " + l for l in line), flush=True)
