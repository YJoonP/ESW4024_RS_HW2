"""Leak check: each member's alone NDCG on A (AB caches) vs A2..A4 (fresh single-seed, correct fits),
and vs a fresh single-seed retrain on A where available (sastta_k1 = SASRec)."""
from ev8 import *
AW = ["A", "A2", "A3", "A4"]
D = load_all(AW)
for m in MODELS:
    vals = {w: torch.nanmean(D[w].nd(-D[w].rank(AB[m]))).item() for w in AW}
    print(f"{m} ({AB[m]} on A, stk_{m} on A2-4): " + " ".join(f"{w}:{v:.4f}" for w, v in vals.items()), flush=True)
print("ensemble:", " ".join(f"{w}:{torch.nanmean(D[w].nd(D[w].rrf())).item():.4f}" for w in AW))
for nm in ("sastta_k1", "slim_l5", "conv_b", "fp_a", "dae"):
    try:
        print(f"{nm} (same code all windows): " + " ".join(f"{w}:{torch.nanmean(D[w].nd(D[w].score_raw(nm))).item():.4f}" for w in AW if os.path.exists(f'cache/{nm}_{w}.npy')), flush=True)
    except Exception as e:
        print(nm, e)
