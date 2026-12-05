"""Validate extrapolated weights (+ length rule) before public probing."""
import sys
sys.argv = [sys.argv[0]]
exec(open("exp/e_bucketw.py").read().split("V = {")[0])
TASTE = ("va", "gc", "ea")
LR = [(0, 20, m, .5) for m in TASTE] + [(200, 1e9, m, 1.5) for m in TASTE]
def with_base(base, rules):
    global W0
    old = dict(W0); W0.update(base)
    try:
        return lambda d: d.nd(rrf_u(d, rules))
    finally:
        pass
CASES = {
    "length rule (public 0.17411)": ({}, LR),
    "extrap + length rule": (dict(sa=1.25, va=.625, gc=.75, ea=.625, sk=.25), LR),
    "sk.5 + length rule": (dict(sk=.25), LR),
    "sk0 + length rule": (dict(sk=0.0), LR),
}
W00 = dict(W0)
for k, (base, rules) in CASES.items():
    W0.clear(); W0.update(W00); W0.update(base)
    print(f"{k:30s}", summ(D, lambda d: d.nd(rrf_u(d, rules)), ref)[1], flush=True)
