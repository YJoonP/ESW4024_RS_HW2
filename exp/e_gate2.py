"""One shared slope for taste members (va, gc, ea): w = W0 * clip(exp(b * z), lo, hi)."""
exec(open("exp/e_gate.py").read().split("GRID =")[0])
TASTE = ("va", "gc", "ea")
for b in (0.5, 0.75, 1.0, 1.25, 1.5):
    for cap in (2.0, 3.0):
        beta = {m: (b if m in TASTE else 0.0) for m in MODELS}
        def f(d, beta=beta, cap=cap):
            s = sum(W0[m] * torch.exp(beta[m] * Z[d.w]).clamp(max=cap) * INV[d.w][m] for m in MODELS)
            return d.nd(s)
        print(f"taste slope {b} cap {cap}", summ(D, f, ref)[1], flush=True)
