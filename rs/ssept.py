"""SSE-PT style SASRec: add a (stochastically shared) user embedding to every input position (Wu et al., RecSys 2020)."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from rs.neural import SASRec, _SASRecNet, _seed


class _SSEPTNet(_SASRecNet):
    def __init__(self, n_users, *a, **k):
        super().__init__(*a, **k)
        d = self.item.embedding_dim
        self.user = nn.Embedding(n_users, d)
        nn.init.normal_(self.user.weight, std=0.02)
        self.cur_u = None

    def forward(self, seq, rat=None):
        L = seq.size(1)
        h = self.item(seq) * self.item.embedding_dim ** 0.5 + self.pos(torch.arange(L, device=seq.device))
        if self.rat is not None:
            h = h + self.rat(rat)
        h = h + self.user(self.cur_u)[:, None, :] * self.item.embedding_dim ** 0.5
        m = self.causal[:L, :L] | (seq == 0)[:, None, :]
        m = m & ~torch.eye(L, dtype=torch.bool, device=seq.device)
        h = self.enc(self.drop(h), mask=m.repeat_interleave(self.n_heads, 0))
        return self.norm(h)


class SSEPT(SASRec):
    def __init__(self, n_users, n_items, sse_p=0.1, **kw):
        super().__init__(n_users, n_items, **kw)
        self.sse_p = sse_p

    def fit(self, df):
        _seed(self.seed)
        dev = self.device
        self.hist = self._seqs(df)
        d = df.sort_values(["userId", "time_idx"])
        self.rats = {u: g.to_numpy() for u, g in d.groupby("userId").rating}
        self.net = _SSEPTNet(self.n_users, self.n_items, self.max_len, self.dim, self.n_blocks, self.n_heads, self.dropout, self.use_rating).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        L, k, xs, ys, rs, us = self.max_len, self.horizon, [], [], [], []
        for u, s in self.hist.items():
            n, sp = len(s), np.concatenate([s, np.zeros(k, s.dtype)])
            r = self.rats[u]
            if self.target_min_rating is not None:
                sp = sp.copy(); sp[:n][r < self.target_min_rating] = 0
            lk = np.where(r >= self.like_thr, 2, 1)
            for e in range(n - 1, 0, -L):
                a = max(0, e - L)
                tg = np.stack([sp[i + 1:i + 1 + k] for i in range(a, e)])
                pad = L - (e - a)
                xs.append(np.pad(s[a:e], (pad, 0))); rs.append(np.pad(lk[a:e], (pad, 0)))
                ys.append(np.pad(tg, ((pad, 0), (0, 0)))); us.append(u)
        X = torch.as_tensor(np.stack(xs), device=dev); Rt = torch.as_tensor(np.stack(rs), device=dev)
        Y = torch.as_tensor(np.stack(ys), device=dev); Us = torch.as_tensor(np.array(us), device=dev)
        self.net.train()
        for ep in range(1, self.epochs + 1):
            for b in torch.randperm(len(X), device=dev).split(self.batch):
                x, y, rt, ub = X[b], Y[b], Rt[b], Us[b]
                if self.sse_p > 0:
                    swap = torch.rand(len(ub), device=dev) < self.sse_p
                    ub = torch.where(swap, torch.randint(0, self.n_users, ub.shape, device=dev), ub)
                self.net.cur_u = ub
                h = self.net(x, rt)
                m = x > 0
                yt = y[m]
                logp = F.log_softmax(self.net.logits(h[m]), -1)
                tm = yt > 0
                g = logp.gather(1, (yt - 1).clamp(min=0))
                loss = -(g * tm).sum() / tm.sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def score(self, users):
        self.net.eval()
        seq = torch.as_tensor(np.stack([self._pad(self.hist.get(u, np.zeros(0, dtype=np.int64))) for u in users]), device=self.device)
        rat = torch.as_tensor(np.stack([self._pad(np.where(self.rats[u] >= self.like_thr, 2, 1)) if u in self.rats
                                        else np.zeros(self.max_len, dtype=np.int64) for u in users]), device=self.device)
        uu = torch.as_tensor(np.asarray(users), device=self.device)
        out = []
        for s in range(0, len(seq), 256):
            self.net.cur_u = uu[s:s + 256]
            out.append(self.net.logits(self.net(seq[s:s + 256], rat[s:s + 256])[:, -1]).cpu().numpy())
        return np.concatenate(out)
