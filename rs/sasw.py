import numpy as np
import torch
import torch.nn.functional as F
from rs.neural import SASRec, _SASRecNet, _seed


class SASRecW(SASRec):
    def __init__(self, n_users, n_items, frac=0.25, hmin=2, hmax=50, pw=0.0, **kw):
        kw.setdefault("epochs", 1100); kw.setdefault("lr", 0.003); kw.setdefault("dropout", 0.3)
        kw.setdefault("use_rating", True); kw.setdefault("target_min_rating", 4.0)
        super().__init__(n_users, n_items, **kw)
        self.frac, self.hmin, self.hmax, self.pw = frac, hmin, hmax, pw

    def fit(self, df):
        _seed(self.seed)
        dev = self.device
        self.hist = self._seqs(df)
        d = df.sort_values(["userId", "time_idx"])
        self.rats = {u: g.to_numpy() for u, g in d.groupby("userId").rating}
        self.net = _SASRecNet(self.n_items, self.max_len, self.dim, self.n_blocks, self.n_heads, self.dropout, self.use_rating).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        L, H, xs, ys, rs = self.max_len, self.hmax, [], [], []
        for u, s in self.hist.items():
            n, r = len(s), self.rats[u]
            tgt = np.where(r >= self.target_min_rating, s, 0)
            lk = np.where(r >= self.like_thr, 2, 1)
            for e in range(n - 1, 0, -L):
                a = max(0, e - L)
                rows = []
                for i in range(a, e):
                    h = int(min(H, max(self.hmin, round(self.frac * (i + 1)))))
                    t = tgt[i + 1:i + 1 + h]
                    rows.append(np.pad(t, (0, H - len(t))))
                pad = L - (e - a)
                xs.append(np.pad(s[a:e], (pad, 0))); rs.append(np.pad(lk[a:e], (pad, 0)))
                ys.append(np.pad(np.stack(rows), ((pad, 0), (0, 0))))
        X = torch.as_tensor(np.stack(xs), device=dev); Rt = torch.as_tensor(np.stack(rs), device=dev)
        Y = torch.as_tensor(np.stack(ys), device=dev)
        self.net.train()
        for ep in range(1, self.epochs + 1):
            for b in torch.randperm(len(X), device=dev).split(self.batch):
                x, y, rt = X[b], Y[b], Rt[b]
                h = self.net(x, rt)
                m = x > 0
                yt = y[m]
                tm = (yt > 0).float()
                cnt = tm.sum(1, keepdim=True)
                w = tm * cnt.clamp(min=1).pow(-self.pw)
                logp = F.log_softmax(self.net.logits(h[m]), -1)
                g = logp.gather(1, (yt - 1).clamp(min=0))
                loss = -(g * w).sum() / w.sum().clamp(min=1e-6)
                opt.zero_grad(); loss.backward(); opt.step()
        return self
