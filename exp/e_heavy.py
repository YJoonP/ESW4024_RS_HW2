"""Heavy users: grid on taste up / seq down, on top of light rule (taste x0.5 for n<20)."""
import sys
sys.argv = [sys.argv[0]]
exec(open("exp/e_bucketw.py").read().split("V = {")[0])
TASTE = ("va", "gc", "ea")
L = [(0, 20, m, .5) for m in TASTE]
ref0 = ref
V = {"light only": L}
for th in (100, 150, 200, 300):
    for f in (1.5, 2.0, 3.0):
        V[f"taste{f} n>={th}"] = L + [(th, 1e9, m, f) for m in TASTE]
V["taste2 n>=200 + sl.5"] = L + [(200, 1e9, m, 2.0) for m in TASTE] + [(200, 1e9, "sl", .5)]
V["taste1.5 n>=100 + taste2 n>=300"] = L + [(100, 300, m, 1.5) for m in TASTE] + [(300, 1e9, m, 2.0) for m in TASTE]
V["light.25 + taste2 n>=200"] = [(0, 20, m, .25) for m in TASTE] + [(200, 1e9, m, 2.0) for m in TASTE]
V["light0 + taste2 n>=200"] = [(0, 20, m, 0.) for m in TASTE] + [(200, 1e9, m, 2.0) for m in TASTE]
for k, r in V.items():
    print(f"{k:34s}", summ(D, lambda d: d.nd(rrf_u(d, r)), ref)[1], flush=True)
