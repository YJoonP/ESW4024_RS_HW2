"""Light users: reduce taste members (va, gc, ea). Grid over threshold and factor."""
import sys
sys.argv = [sys.argv[0]]
exec(open("exp/e_bucketw.py").read().split("V = {")[0])
TASTE = ("va", "gc", "ea")
V = {}
for th in (15, 20, 25, 30, 40):
    for f in (0.5, 0.25, 0.0):
        V[f"taste{f} n<{th}"] = [(0, th, m, f) for m in TASTE]
V["taste.5 n<20 + taste.75 n<40"] = [(0, 20, m, .5) for m in TASTE] + [(20, 40, m, .75) for m in TASTE]
V["seq1.5 n<20"] = [(0, 20, m, 1.5) for m in ("sl", "sa", "fa", "sk")]
V["taste.5 n<20 + taste1.5 n>=200"] = [(0, 20, m, .5) for m in TASTE] + [(200, 1e9, m, 1.5) for m in TASTE]
for k, r in V.items():
    print(f"{k:32s}", summ(D, lambda d: d.nd(rrf_u(d, r)), ref)[1], flush=True)
