"""FutureSAS: SASRec whose target at each position is the liked set of the next h_u items, h_u = clip(frac * n_u, kmin, kmax).
Matches the test task (last ~20% of each user's history) better than a fixed next-5 horizon."""
import numpy as np
import torch
import torch.nn.functional as F
from rs.neural import SASRec, _SASRecNet, _seed


class FutureSAS(SASRec):
    def __init__(self, n_users, n_items, frac=0.25, kmin=5, kmax=40, **kw):
        kw.setdefault("epochs", 1100); kw.setdefault("lr", 0.003); kw.setdefault("dropout", 0.3)
        kw.setdefault("use_rating", True); kw.setdefault("target_min_rating", 4.0)
        super().__init__(n_users, n_items, **kw)
        self.frac, self.kmin, self.kmax = frac, kmin, kmax

    def fit(self, df):
        _seed(self.seed); dev = self.device
        self.hist = self._seqs(df)
        d = df.sort_values(["userId", "time_idx"])
        self.rats = {u: g.to_numpy() for u, g in d.groupby("userId").rating}
        self.net = _SASRecNet(self.n_items, self.max_len, self.dim, self.n_blocks, self.n_heads, self.dropout, self.use_rating).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        L, K, xs, ys, rs = self.max_len, self.kmax, [], [], []
        for u, s in self.hist.items():
            n = len(s); k = int(np.clip(round(self.frac * n), self.kmin, self.kmax))
            r = self.rats[u]; sp = np.concatenate([s, np.zeros(K, s.dtype)]).copy()
            sp[:n][r < self.target_min_rating] = 0
            lk = np.where(r >= self.like_thr, 2, 1)
            for e in range(n - 1, 0, -L):
                a = max(0, e - L)
                tg = np.zeros((e - a, K), dtype=s.dtype)
                for j, i in enumerate(range(a, e)): tg[j, :k] = sp[i + 1:i + 1 + k]
                pad = L - (e - a)
                xs.append(np.pad(s[a:e], (pad, 0))); rs.append(np.pad(lk[a:e], (pad, 0))); ys.append(np.pad(tg, ((pad, 0), (0, 0))))
        X = torch.as_tensor(np.stack(xs), device=dev); Rt = torch.as_tensor(np.stack(rs), device=dev); Y = torch.as_tensor(np.stack(ys), device=dev)
        self.net.train()
        for ep in range(1, self.epochs + 1):
            for b in torch.randperm(len(X), device=dev).split(self.batch):
                x, y, rt = X[b], Y[b], Rt[b]
                h = self.net(x, rt); m = x > 0; yt = y[m]
                logp = F.log_softmax(self.net.logits(h[m]), -1)
                tm = yt > 0
                g = logp.gather(1, (yt - 1).clamp(min=0))
                loss = -(g * tm).sum() / tm.sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); opt.step()
        return self
