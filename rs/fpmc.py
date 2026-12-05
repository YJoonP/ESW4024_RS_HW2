"""FPMC-style hybrid: user taste <p_u, q_i> + recent-window transition <sum_k w_k r_{j_k}, s_i> + b_i.
Full-softmax CE on liked items among the next `horizon` positions, at every position of every user."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F


class _Net(nn.Module):
    def __init__(self, nu, ni, dim, K, dropout, mode):
        super().__init__()
        self.mode = mode
        self.P = nn.Embedding(nu, dim); self.Q = nn.Embedding(ni, dim)
        self.R = nn.Embedding(ni + 1, dim, padding_idx=0); self.S = nn.Embedding(ni, dim)
        self.rat = nn.Embedding(3, dim, padding_idx=0)
        self.pw = nn.Parameter(torch.zeros(K))
        self.b = nn.Parameter(torch.zeros(ni))
        self.drop = nn.Dropout(dropout)
        for e in (self.P, self.Q, self.R, self.S, self.rat): nn.init.normal_(e.weight, std=0.05)

    def forward(self, u, win, wr):
        # win: [B, K] last-K items (+1, 0 = pad), most recent last; wr: rating type 1/2
        m = (win > 0).float()
        w = torch.softmax(self.pw, 0)[None, :] * m
        w = w / w.sum(1, keepdim=True).clamp(min=1e-9)
        ctx = ((self.R(win) + self.rat(wr)) * w[..., None]).sum(1)
        ctx = self.drop(ctx); pu = self.drop(self.P(u))
        if self.mode == "trans":
            return -((ctx + pu)[:, None, :] - self.S.weight[None]).pow(2).sum(-1) + self.b
        return pu @ self.Q.weight.T + ctx @ self.S.weight.T + self.b


class FPMC:
    def __init__(self, n_users, n_items, dim=64, K=5, horizon=5, epochs=60, batch=512, lr=2e-3, wd=0.0, dropout=0.3,
                 seed=0, device="cuda", mode="fpmc", like_thr=4.0):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _windows(self, items, rats, upto):
        K = self.K; a = max(0, upto - K)
        w = np.zeros(K, np.int64); r = np.zeros(K, np.int64)
        seg = items[a:upto] + 1; rs = np.where(rats[a:upto] >= self.like_thr, 2, 1)
        w[K - len(seg):] = seg; r[K - len(seg):] = rs
        return w, r

    def fit(self, df):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        dev = self.device
        d = df.sort_values(["userId", "time_idx"])
        self.hist = {u: (g.movieId.to_numpy(), g.rating.to_numpy()) for u, g in d.groupby("userId")}
        U, W, WR, Y = [], [], [], []
        h = self.horizon
        for u, (it, rt) in self.hist.items():
            n = len(it)
            for t in range(1, n):
                tg = [x for x, r in zip(it[t:t + h], rt[t:t + h]) if r >= self.like_thr]
                if not tg: continue
                w, r = self._windows(it, rt, t)
                y = np.full(h, -1, np.int64); y[:len(tg)] = tg
                U.append(u); W.append(w); WR.append(r); Y.append(y)
        U = torch.as_tensor(np.array(U), device=dev); W = torch.as_tensor(np.stack(W), device=dev)
        WR = torch.as_tensor(np.stack(WR), device=dev); Y = torch.as_tensor(np.stack(Y), device=dev)
        self.net = _Net(self.n_users, self.n_items, self.dim, self.K, self.dropout, self.mode).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        self.net.train()
        for _ in range(self.epochs):
            for b in torch.randperm(len(U), device=dev).split(self.batch):
                lp = F.log_softmax(self.net(U[b], W[b], WR[b]), -1)
                y = Y[b]; m = y >= 0
                loss = -(lp.gather(1, y.clamp(min=0)) * m).sum() / m.sum()
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def score(self, users):
        self.net.eval(); dev = self.device
        W, WR = [], []
        for u in users:
            it, rt = self.hist.get(u, (np.zeros(0, np.int64), np.zeros(0)))
            w, r = self._windows(it, rt, len(it)); W.append(w); WR.append(r)
        u = torch.as_tensor(np.asarray(users), device=dev)
        W = torch.as_tensor(np.stack(W), device=dev); WR = torch.as_tensor(np.stack(WR), device=dev)
        return torch.cat([self.net(u[s:s + 256], W[s:s + 256], WR[s:s + 256]) for s in range(0, len(u), 256)]).cpu().numpy()
