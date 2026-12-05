import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FutureAE:
    def __init__(self, n_users, n_items, hidden=600, dropout=0.5, epochs=300, batch=128, lr=1e-3, wd=0.0, seed=0,
                 device="cuda", low_w=0.5, tau_rel=0.15, horizon=0.25, min_cut=0.3, mask_seen=True, aux=0.0, layers=1, neg=0.0, neg_thr=2.5, tgt_low=0.0, abs_taus=()):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _inputs(self, cut):
        pos, L = self.pos, self.like
        seen = (pos >= 0) & (pos < cut[:, None])
        base = torch.where(L > 0, 1.0, torch.where(L < 0, -self.neg, torch.full_like(L, self.low_w))) * seen
        age = (cut[:, None] - 1 - pos).clamp(min=0)
        rec = base * torch.exp(-age / (self.tau_rel * cut[:, None]).clamp(min=3.0))
        ch = [F.normalize(base), F.normalize(rec)] + [F.normalize(base * torch.exp(-age / t)) for t in self.abs_taus]
        return torch.cat(ch, 1), seen

    def fit(self, df):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        dev = self.device
        u, i = df.userId.to_numpy(), df.movieId.to_numpy()
        pos = -torch.ones(self.n_users, self.n_items); pos[u, i] = torch.as_tensor(df.time_idx.to_numpy(), dtype=torch.float32)
        like = torch.zeros(self.n_users, self.n_items); rr = df.rating.to_numpy(); like[u, i] = torch.as_tensor(np.where(rr >= 4.0, 1.0, np.where((rr <= self.neg_thr) & (self.neg > 0), -1.0, 0.0)).astype(np.float32))
        self.pos, self.like = pos.to(dev), like.to(dev)
        self.n = (self.pos >= 0).sum(1).float()
        mods, d = [], (2 + len(self.abs_taus)) * self.n_items
        for _ in range(self.layers):
            mods += [nn.Linear(d, self.hidden), nn.Tanh()]; d = self.hidden
        self.net = nn.Sequential(*mods, nn.Linear(d, self.n_items)).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        rows = torch.nonzero(self.n >= 8).squeeze(1)
        for _ in range(self.epochs):
            for b in rows[torch.randperm(len(rows), device=dev)].split(self.batch):
                n = self.n[b]
                c = torch.rand(len(b), device=dev) * (1 / (1 + self.horizon) - self.min_cut) + self.min_cut
                cut = (c * n).floor().clamp(min=4)
                end = (cut * (1 + self.horizon)).ceil().clamp(min=cut + 2)
                saved = (self.pos, self.like); self.pos, self.like = self.pos[b], self.like[b]
                x, seen = self._inputs(cut)
                p = self.pos; inw = ((p >= cut[:, None]) & (p < end[:, None])).float(); T = inw * (self.like > 0).float() + self.tgt_low * inw * (self.like <= 0).float()
                self.pos, self.like = saved
                logit = self.net(F.dropout(x, self.dropout, True))
                if self.mask_seen and not self.aux:
                    logit = logit.masked_fill(seen, -1e9)
                lp = F.log_softmax(logit, -1)
                loss = -(lp * T).sum(-1).mean()
                if self.aux:
                    loss = loss - self.aux * (lp * (seen.float() * (self.like[b] > 0).float())).sum(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def score(self, users):
        self.net.eval()
        b = torch.as_tensor(users, device=self.device)
        saved = (self.pos, self.like); self.pos, self.like = self.pos[b], self.like[b]
        x, _ = self._inputs(self.n[b]); self.pos, self.like = saved
        return self.net(x).cpu().numpy()


class SeqKNN:
    def __init__(self, n_users, n_items, k=100, lam_u=0.15, lam_v=20.0, back=0.3, low_w=0.5, device="cuda", sim_pow=1.0, rel_v=0.0):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        self.df = df
        return self

    @torch.no_grad()
    def score(self, users):
        dev, df = self.device, self.df
        u, i, t = df.userId.to_numpy(), df.movieId.to_numpy(), df.time_idx.to_numpy()
        n = np.bincount(u, minlength=self.n_users).astype(np.float32)
        age = n[u] - 1 - t
        W = torch.zeros(self.n_users, self.n_items, device=dev)
        W[u, i] = torch.as_tensor(np.exp(-age / np.maximum(3.0, self.lam_u * n[u])), dtype=torch.float32, device=dev)
        B = (W > 0).float()
        Wq = W[torch.as_tensor(users, device=dev)]
        sim = (Wq @ B.T) / (Wq.sum(1, keepdim=True) * B.sum(1)[None, :].sqrt().clamp(min=1))
        sim[torch.arange(len(users)), torch.as_tensor(users, device=dev)] = 0
        if self.k < self.n_users:
            th = sim.topk(self.k, 1).values[:, -1:]
            sim = torch.where(sim >= th, sim, torch.zeros_like(sim))
        sim = sim.pow(self.sim_pow)
        out = torch.zeros(len(users), self.n_items, device=dev)
        lw = np.where(df.rating.to_numpy() >= 4.0, 1.0, self.low_w)
        for v, g in df.groupby("userId").indices.items():
            a = sim[:, v]
            if not (a > 0).any():
                continue
            it = torch.as_tensor(i[g], device=dev); p = torch.as_tensor(t[g], dtype=torch.float32, device=dev)
            d = p[None, :] - p[:, None]
            lam = max(3.0, self.rel_v * len(g)) if self.rel_v else self.lam_v
            K = torch.exp(-d.abs() / lam) * torch.where(d > 0, 1.0, self.back)
            K.fill_diagonal_(0)
            c = (Wq[:, it] @ K) * torch.as_tensor(lw[g], dtype=torch.float32, device=dev)[None, :]
            out[:, it] += a[:, None] * c
        return out.cpu().numpy()


class FutureAE2(FutureAE):
    def __init__(self, n_users, n_items, taus=(0.05, 0.15, 0.4), split_rating=True, tgt_low=0.0, **kw):
        kw.setdefault("min_cut", 0.1)
        super().__init__(n_users, n_items, **kw)
        self.taus, self.split_rating, self.tgt_low = taus, split_rating, tgt_low

    def _inputs(self, cut):
        pos, L, R = self.pos, self.like, self.rt
        seen = (pos >= 0) & (pos < cut[:, None])
        age = (cut[:, None] - 1 - pos).clamp(min=0)
        lw = torch.where(L > 0, 1.0, self.low_w) * seen
        ch = []
        if self.split_rating:
            ch += [F.normalize(L * seen), F.normalize(((R > 2.5) & (R < 4)).float() * seen), F.normalize((R <= 2.5).float() * (R > 0).float() * seen)]
        else:
            ch += [F.normalize(lw)]
        for t in self.taus:
            ch.append(F.normalize(lw * torch.exp(-age / (t * cut[:, None]).clamp(min=3.0))))
        return torch.cat(ch, 1), seen

    def fit(self, df):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        dev = self.device
        u, i = df.userId.to_numpy(), df.movieId.to_numpy()
        pos = -torch.ones(self.n_users, self.n_items); pos[u, i] = torch.as_tensor(df.time_idx.to_numpy(), dtype=torch.float32)
        rt = torch.zeros(self.n_users, self.n_items); rt[u, i] = torch.as_tensor(df.rating.to_numpy(), dtype=torch.float32)
        self.pos, self.rt = pos.to(dev), rt.to(dev); self.like = (self.rt >= 4.0).float()
        self.n = (self.pos >= 0).sum(1).float()
        d = self.n_items * (len(self.taus) + (3 if self.split_rating else 1)); mods = []
        for _ in range(self.layers):
            mods += [nn.Linear(d, self.hidden), nn.Tanh()]; d = self.hidden
        self.net = nn.Sequential(*mods, nn.Linear(d, self.n_items)).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        rows = torch.nonzero(self.n >= 8).squeeze(1)
        full = (self.pos, self.like, self.rt)
        for _ in range(self.epochs):
            for b in rows[torch.randperm(len(rows), device=dev)].split(self.batch):
                n = self.n[b]
                c = torch.rand(len(b), device=dev) * (1 / (1 + self.horizon) - self.min_cut) + self.min_cut
                cut = (c * n).floor().clamp(min=4); end = (cut * (1 + self.horizon)).ceil().clamp(min=cut + 2)
                self.pos, self.like, self.rt = full[0][b], full[1][b], full[2][b]
                x, seen = self._inputs(cut)
                fut = ((self.pos >= cut[:, None]) & (self.pos < end[:, None])).float()
                T = fut * self.like + self.tgt_low * fut * (1 - self.like)
                self.pos, self.like, self.rt = full
                logit = self.net(F.dropout(x, self.dropout, True))
                if self.mask_seen:
                    logit = logit.masked_fill(seen, -1e9)
                loss = -(F.log_softmax(logit, -1) * T).sum(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def score(self, users):
        self.net.eval()
        b = torch.as_tensor(users, device=self.device); full = (self.pos, self.like, self.rt)
        self.pos, self.like, self.rt = full[0][b], full[1][b], full[2][b]
        x, _ = self._inputs(self.n[b]); self.pos, self.like, self.rt = full
        return self.net(x).cpu().numpy()
