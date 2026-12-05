import sys
import numpy as np
from rs.lab import Lab, ranks, MODELS, W0, AB
from rs.common import Bench
L = Lab()
for name in sys.argv[1:]:
    out = f"{name:28s}"
    for w in "AB":
        try: s = L.member(name, w)
        except FileNotFoundError: out += f" | {w}: missing"; continue
        excl = L.W[w]["excl"]; base = L.base_rrf(w)
        a, b0 = L.nd(w, s), L.nd(w, base)
        out += f" | {w}: alone {np.nanmean(a):.4f}"
        for wt in (0.5, 1.0):
            e = L.nd(w, base + wt / (60 + ranks(s, excl))); d = Bench.paired(e, b0)
            out += f" +{wt}:{d[0]:+.4f}±{d[1]:.4f}"
    print(out, flush=True)
