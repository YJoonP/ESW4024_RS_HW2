from ev8 import *
D = load_all()
ref = {w: D[w].nd(D[w].rrf()) for w in WIN}
for m in MODELS:
    for lab, f in (("drop", 0.0), ("x2", 2.0)):
        wts = dict(W0); wts[m] = W0[m] * f
        o, s = summ(D, lambda d: d.nd(d.rrf(wts)), ref)
        dA, dB = (o["A"] - torch.nanmean(ref["A"]).item()), (o["B"] - torch.nanmean(ref["B"]).item())
        dC = np.mean([o[w] - torch.nanmean(ref[w]).item() for w in CW])
        print(f"{m} {lab:4s} dC {dC:+.4f} dB {dB:+.4f} dA {dA:+.4f}", flush=True)
