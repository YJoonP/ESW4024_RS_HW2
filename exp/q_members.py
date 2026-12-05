from ev8 import *
D = load_all(["A","B"])
for m, n in AB.items():
    print(m, n, " ".join(f"{w}:{torch.nanmean(D[w].nd(-D[w].rank(n))).item():.4f}" for w in D), flush=True)
print("ens", " ".join(f"{w}:{torch.nanmean(D[w].nd(D[w].rrf())).item():.4f}" for w in D))
