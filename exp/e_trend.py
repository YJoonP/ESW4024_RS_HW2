from ev8 import *
D = load_all()
ref = {w: D[w].nd(D[w].rrf()) for w in WIN}
V = {"taste1.5": dict(W0, va=.75, gc=.75, ea=.75), "sk0": dict(W0, sk=0), "taste1.5+sk0": dict(W0, va=.75, gc=.75, ea=.75, sk=0),
     "taste2": dict(W0, va=1, gc=1, ea=1), "taste1.5+sk.25": dict(W0, va=.75, gc=.75, ea=.75, sk=.25)}
for n, wts in V.items():
    print(f"{n:16s}", summ(D, lambda d: d.nd(d.rrf(wts)), ref)[1], flush=True)
