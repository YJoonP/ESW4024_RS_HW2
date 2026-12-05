import sys, os, re, glob, torch, numpy as np
sys.path.insert(0, "/home/youngjoon/recommendation/exp")
from ev8 import *
D = load_all(["A", "B"])
names = sorted({os.path.basename(p)[:-6] for p in glob.glob("cache/*_A.npy")} & {os.path.basename(p)[:-6] for p in glob.glob("cache/*_B.npy")})
FAM = dict(sl=r"^(sl_|m_sl_|m_sr_)", sa=r"^(sas_|m_sas)", va=r"^(vae|recvae)", gc=r"^m_gcn", ea=r"^m_ease", fa=r"^(fae|m_fae|faemc)", sk=r"^m_sknn")
def z(d, name):
    s = d.score_raw(name).masked_fill(d.excl, float("nan"))
    mu = torch.nanmean(s, 1, keepdim=True); sd = torch.sqrt(torch.nanmean((s - mu) ** 2, 1, keepdim=True))
    return torch.nan_to_num((s - mu) / (sd + 1e-9), nan=-1e9)
alone = {}
for n in names:
    try: alone[n] = {w: torch.nanmean(D[w].nd(D[w].score_raw(n))).item() for w in "AB"}
    except Exception as e: print("skip", n, e)
for m, rx in FAM.items():
    fam = [n for n in alone if re.match(rx, n)]
    print(m, " ".join(f"{n}:{alone[n]['A']:.3f}/{alone[n]['B']:.3f}" for n in sorted(fam, key=lambda n: -(alone[n]['A'] + alone[n]['B']))), flush=True)
ref = {w: D[w].nd(D[w].rrf()) for w in "AB"}
def ens_with(d, m, sc):
    base = d.rrf({k: v for k, v in W0.items() if k != m})
    return base + W0[m] / (60 + to_rank(sc, d.excl))
for m, rx in FAM.items():
    fam = [n for n in alone if re.match(rx, n) and n != AB[m]]
    for topk_ in (1, 2, 4, 8):
        res = {}
        for w in "AB":
            o = "B" if w == "A" else "A"
            pick = sorted(fam, key=lambda n: -alone[n][o])[:topk_]          # chosen on the other window
            d = D[w]; sc = (z(d, AB[m]) + sum(z(d, n) for n in pick)) / (1 + len(pick))
            v = d.nd(ens_with(d, m, sc)); dd = (v - ref[w]); dd = dd[~torch.isnan(dd)]
            res[w] = (dd.mean().item(), dd.std().item() / len(dd) ** .5, pick)
        print(f"bag {m} top{topk_}: A {res['A'][0]:+.4f}±{res['A'][1]:.4f} B {res['B'][0]:+.4f}±{res['B'][1]:.4f} | picksA {res['A'][2][:4]} picksB {res['B'][2][:4]}", flush=True)
