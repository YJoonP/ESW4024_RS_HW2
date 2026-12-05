import sys, glob, os
import numpy as np, torch
from rs.common import load, Bench
tr, te, nu, ni = load()
b = Bench(tr, te, ni, frac_range=(0.1, 0.3))
dev = "cuda:0"
names = sorted(os.path.basename(f)[:-6] for f in glob.glob("cache/*_A.npy") if os.path.exists(f[:-6] + "_B.npy"))
names = [n for n in names if n not in ("rrf_base", "era", "birth") and not n.startswith("m_bert")]
disc = torch.tensor(1 / np.log2(np.arange(2, 22)), device=dev, dtype=torch.float32)
D = {}
for w, (fit, v) in b.windows.items():
    excl = torch.tensor(b.excl[w], device=dev)
    g = v[v.rating >= 4].groupby("userId").movieId.apply(set)
    Tm = torch.zeros(len(b.users), ni, device=dev)
    for k, u in enumerate(b.users):
        t = list(g.get(u, ())); Tm[k, t] = 1
    nt = Tm.sum(1); idcg = torch.tensor([disc[: int(min(n, 20))].sum().item() if n else np.nan for n in nt.cpu().numpy()], device=dev)
    R = []
    for n in names:
        s = torch.tensor(np.load(f"cache/{n}_{w}.npy"), device=dev, dtype=torch.float32).masked_fill(excl, -float("inf"))
        r = torch.empty_like(s); r.scatter_(1, s.argsort(1, descending=True), torch.arange(1, ni + 1, device=dev, dtype=torch.float32).expand_as(s))
        R.append((1 / (60 + r)).half().cpu())
    D[w] = (torch.stack(R), Tm, idcg, excl)
    print(w, "loaded", len(names), flush=True)


def nd(w, s):
    R, Tm, idcg, excl = D[w]
    top = s.masked_fill(excl, -1).topk(20, 1).indices
    return (Tm.gather(1, top) * disc).sum(1) / idcg


def run(mask, steps=40, step_w=0.25, verbose=False):
    cur = {w: torch.zeros(len(b.users), ni, device=dev) for w in D}; picks = []; best = -1
    for it in range(steps):
        sc = []
        for j in range(len(names)):
            sc.append(np.mean([np.nanmean(nd(w, cur[w] + step_w * D[w][0][j].to(dev).float())[mask].cpu().numpy()) for w in D]))
        j = int(np.argmax(sc))
        if sc[j] <= best + 1e-5: break
        best = sc[j]; picks.append(j)
        for w in D: cur[w] += step_w * D[w][0][j].to(dev).float()
        if verbose: print(f"  step {it:2d} +{names[j]:28s} mean(A,B)={best:.4f}", flush=True)
    return picks, cur


full = torch.ones(len(b.users), dtype=torch.bool, device=dev)
ref = {"sl_lw.5": 1, "sas_rin_t4": 1, "vae_vae": .5, "m_gcn_ssm256_ep600": .5, "m_ease_liked_l100": .5, "fae3": 1, "m_sknn_d": .5}
refs = {w: sum(a * D[w][0][names.index(n)].to(dev).float() for n, a in ref.items()) for w in D}
rng = np.random.default_rng(0); perm = rng.permutation(len(b.users))
for f in range(2):
    m = torch.zeros(len(b.users), dtype=torch.bool, device=dev); m[perm[f::2]] = True
    picks, cur = run(m)
    out = {w: (np.nanmean(nd(w, cur[w])[~m].cpu().numpy()), np.nanmean(nd(w, refs[w])[~m].cpu().numpy()), np.nanmean(nd(w, cur[w])[m].cpu().numpy()), np.nanmean(nd(w, refs[w])[m].cpu().numpy())) for w in D}
    print(f"fold {f}: " + " | ".join(f"{w}: held-out greedy {o[0]:.4f} vs ref7 {o[1]:.4f}; in-sample {o[2]:.4f} vs {o[3]:.4f}" for w, o in out.items()), flush=True)
picks, cur = run(full, verbose=True)
from collections import Counter
print("FINAL weights:", {names[j]: c * 0.25 for j, c in Counter(picks).most_common()})
print("FINAL A/B:", {w: round(float(np.nanmean(nd(w, cur[w]).cpu().numpy())), 4) for w in D}, "ref7:", {w: round(float(np.nanmean(nd(w, refs[w]).cpu().numpy())), 4) for w in D})
