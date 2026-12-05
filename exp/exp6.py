"""Val score of each past submitted ensemble vs its public score."""
import sys, torch, numpy as np
sys.path.insert(0, "/data/youngjoon/recommendation/exp")
import ev8
from ev8 import *
D = load_all(WIN)
AB2 = dict(AB); AB2["ea"] = "m_ease_liked_l100"
ev8.AB["_el"] = "m_ease_liked_l100"   # not in base map -> on C use cache name; emulate via path override
def path2(name, w):
    if w.startswith("C") and name == "m_ease_liked_l100": return f"cache/stk_ea_{w}.npy"
    return ev8_path(name, w)
ev8_path = ev8.path; ev8.path = path2
CF = [("E3 sl+sa+va", dict(sl=1, sa=1, va=.5), AB, 0.16093),
      ("E4 +gc", dict(sl=1, sa=1, va=.5, gc=.5), AB, 0.16595),
      ("E5 +ea(liked)", dict(sl=1, sa=1, va=.5, gc=.5, ea=.5), AB2, 0.16946),
      ("E6 +fa+sk", dict(sl=1, sa=1, va=.5, gc=.5, ea=.5, fa=1, sk=.5), AB2, 0.17126),
      ("E7 ea->neg", dict(sl=1, sa=1, va=.5, gc=.5, ea=.5, fa=1, sk=.5), AB, 0.17338),
      ("taste only va+gc+ea", dict(va=1, gc=1, ea=1), AB2, 0.13363)]
prev = None
for name, wts, names, pub in CF:
    v = {w: torch.nanmean(D[w].nd(D[w].rrf(wts, names))).item() for w in WIN}
    cm = np.mean([v[w] for w in CW])
    line = f"{name:22s} pub {pub:.5f} | A {v['A']:.4f} B {v['B']:.4f} C {cm:.4f} | pub/A {pub/v['A']:.3f} pub/B {pub/v['B']:.3f} pub/C {pub/cm:.3f}"
    if prev and not name.startswith("taste"):
        line += f" | d_pub {pub-prev[3]:+.4f} d_A {v['A']-prev[0]:+.4f} d_B {v['B']-prev[1]:+.4f} d_C {cm-prev[2]:+.4f}"
    print(line, flush=True)
    if not name.startswith("taste"): prev = (v["A"], v["B"], cm, pub)
