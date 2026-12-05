"""Probe: pure liked-popularity (excluding seen). Prints A/A2/B val and writes the submission."""
from ev8 import *
import pandas as pd
def lpop(fit):
    return torch.tensor(np.bincount(fit.movieId[fit.rating >= 4], minlength=ni).astype(np.float32), device=DEV)
for w in ("A", "A2", "A3", "A4", "B"):
    d = W(w); s = lpop(d.fit)[None, :].expand(len(U), -1)
    print(w, "liked-pop NDCG", round(torch.nanmean(d.nd(s)).item(), 4), "| ensemble", round(torch.nanmean(d.nd(d.rrf())).item(), 4), flush=True)
from rs.common import seen_mask
excl = torch.tensor(seen_mask(tr, te.userId.to_numpy(), ni), device=DEV)
s = lpop(tr)[None, :].expand(len(te), -1).masked_fill(excl, -float("inf"))
recs = s.topk(20, 1).indices.cpu().numpy()
pd.DataFrame({"id": te.id, "recommendations": [" ".join(map(str, r)) for r in recs]}).to_csv("outputs/1_to_submit/probe_likedpop.csv", index=False)
print("wrote probe_likedpop")
