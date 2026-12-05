import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _NeuMFNet(nn.Module):
    def __init__(self, n_users, n_items, dim, mlp_layers, dropout):
        super().__init__()
        self.u_gmf, self.i_gmf = nn.Embedding(n_users, dim), nn.Embedding(n_items, dim)
        self.u_mlp, self.i_mlp = nn.Embedding(n_users, dim), nn.Embedding(n_items, dim)
        layers, d = [], 2 * dim
        for h in mlp_layers:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(dim + d, 1)
        for e in (self.u_gmf, self.i_gmf, self.u_mlp, self.i_mlp):
            nn.init.normal_(e.weight, std=0.01)

    def forward(self, u, i):
        g = self.u_gmf(u) * self.i_gmf(i)
        m = self.mlp(torch.cat([self.u_mlp(u), self.i_mlp(i)], -1))
        return self.out(torch.cat([g, m], -1)).squeeze(-1)


class NeuMF:

    def __init__(self, n_users, n_items, dim=64, mlp_layers=(128, 64, 32), dropout=0.1, n_neg=4,
                 epochs=20, batch=4096, lr=1e-3, wd=0.0, seed=0, device="cuda"):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        _seed(self.seed)
        dev = self.device
        self.net = _NeuMFNet(self.n_users, self.n_items, self.dim, self.mlp_layers, self.dropout).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        u_pos = torch.as_tensor(df.userId.to_numpy(), device=dev)
        i_pos = torch.as_tensor(df.movieId.to_numpy(), device=dev)
        seen = torch.zeros(self.n_users, self.n_items, dtype=torch.bool, device=dev)
        seen[u_pos, i_pos] = True
        n = len(u_pos)
        self.net.train()
        for _ in range(self.epochs):
            u_neg = u_pos.repeat(self.n_neg)
            i_neg = torch.randint(0, self.n_items, (len(u_neg),), device=dev)
            bad = seen[u_neg, i_neg]
            while bad.any():
                i_neg[bad] = torch.randint(0, self.n_items, (int(bad.sum()),), device=dev)
                bad = seen[u_neg, i_neg]
            u = torch.cat([u_pos, u_neg]); i = torch.cat([i_pos, i_neg])
            y = torch.cat([torch.ones(n, device=dev), torch.zeros(len(u_neg), device=dev)])
            perm = torch.randperm(len(u), device=dev)
            for s in range(0, len(u), self.batch):
                b = perm[s:s + self.batch]
                loss = F.binary_cross_entropy_with_logits(self.net(u[b], i[b]), y[b])
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def score(self, users):
        self.net.eval()
        items = torch.arange(self.n_items, device=self.device)
        out = []
        for u in users:
            uu = torch.full((self.n_items,), int(u), device=self.device)
            out.append(self.net(uu, items).float().cpu().numpy())
        return np.stack(out)


class _SASRecNet(nn.Module):
    def __init__(self, n_items, max_len, dim, n_blocks, n_heads, dropout, use_rating=False, bidir=False):
        super().__init__()
        self.n_heads, self.bidir, self.n_items = n_heads, bidir, n_items
        self.item = nn.Embedding(n_items + (2 if bidir else 1), dim, padding_idx=0)
        self.rat = nn.Embedding(3, dim, padding_idx=0) if use_rating else None
        self.pos = nn.Embedding(max_len, dim)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(dim, n_heads, dim * 4, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_blocks)
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("causal", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1))

    def forward(self, seq, rat=None):
        L = seq.size(1)
        h = self.item(seq) * self.item.embedding_dim ** 0.5 + self.pos(torch.arange(L, device=seq.device))
        if self.rat is not None:
            h = h + self.rat(rat)
        m = (torch.zeros_like(self.causal[:L, :L]) if self.bidir else self.causal[:L, :L]) | (seq == 0)[:, None, :]
        m = m & ~torch.eye(L, dtype=torch.bool, device=seq.device)
        h = self.enc(self.drop(h), mask=m.repeat_interleave(self.n_heads, 0))
        return self.norm(h)

    def logits(self, h):
        return h @ self.item.weight[1:self.n_items + 1].T


class SASRec:
    Net = None

    def __init__(self, n_users, n_items, max_len=200, dim=64, n_blocks=2, n_heads=2, dropout=0.2,
                 epochs=200, batch=128, lr=1e-3, wd=0.0, seed=0, device="cuda", on_epoch=None, horizon=1,
                 use_rating=False, target_min_rating=None, like_thr=4.0, seq_min_rating=None, in_mask=0.0, cl_w=0.0, cl_tau=0.2):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _seqs(self, df):
        d = df.sort_values(["userId", "time_idx"])
        return {u: g.to_numpy() + 1 for u, g in d.groupby("userId").movieId}

    def _pad(self, s):
        s = s[-self.max_len:]
        return np.pad(s, (self.max_len - len(s), 0))

    def fit(self, df):
        _seed(self.seed)
        dev = self.device
        if self.seq_min_rating is not None:
            df = df[df.rating >= self.seq_min_rating]
        self.hist = self._seqs(df)
        d = df.sort_values(["userId", "time_idx"])
        self.rats = {u: g.to_numpy() for u, g in d.groupby("userId").rating}
        self.net = (self.Net or _SASRecNet)(self.n_items, self.max_len, self.dim, self.n_blocks, self.n_heads, self.dropout,
                              self.use_rating).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        L, k, xs, ys, rs = self.max_len, self.horizon, [], [], []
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
                xs.append(np.pad(s[a:e], (pad, 0)))
                rs.append(np.pad(lk[a:e], (pad, 0)))
                ys.append(np.pad(tg, ((pad, 0), (0, 0))))
        X = torch.as_tensor(np.stack(xs), device=dev)
        Rt = torch.as_tensor(np.stack(rs), device=dev)
        Y = torch.as_tensor(np.stack(ys), device=dev)
        self.net.train()
        for ep in range(1, self.epochs + 1):
            for b in torch.randperm(len(X), device=dev).split(self.batch):
                x, y, rt = X[b], Y[b], Rt[b]
                if self.in_mask > 0:
                    drop = (torch.rand(x.shape, device=dev) < self.in_mask) & (x > 0)
                    x, rt = x.masked_fill(drop, 0), rt.masked_fill(drop, 0)
                h = self.net(x, rt)
                m = x > 0
                yt = y[m]
                logp = F.log_softmax(self.net.logits(h[m]), -1)
                tm = yt > 0
                g = logp.gather(1, (yt - 1).clamp(min=0))
                loss = -(g * tm).sum() / tm.sum().clamp(min=1)
                if self.cl_w > 0:
                    h2 = self.net(x, rt)
                    pick = torch.multinomial(m.float() + 1e-6, 2)
                    pick[:, 0] = x.size(1) - 1
                    ar = torch.arange(len(x), device=dev)
                    for c in range(2):
                        z1 = F.normalize(h[ar, pick[:, c]], dim=-1); z2 = F.normalize(h2[ar, pick[:, c]], dim=-1)
                        lg = z1 @ z2.T / self.cl_tau
                        loss = loss + 0.25 * self.cl_w * (F.cross_entropy(lg, ar) + F.cross_entropy(lg.T, ar))
                opt.zero_grad(); loss.backward(); opt.step()
            if self.on_epoch is not None:
                self.on_epoch(self, ep)
                self.net.train()
        return self

    @torch.no_grad()
    def score(self, users):
        self.net.eval()
        seq = torch.as_tensor(np.stack([self._pad(self.hist.get(u, np.zeros(0, dtype=np.int64))) for u in users]),
                              device=self.device)
        rat = torch.as_tensor(np.stack([self._pad(np.where(self.rats[u] >= self.like_thr, 2, 1)) if u in self.rats
                                        else np.zeros(self.max_len, dtype=np.int64) for u in users]), device=self.device)
        out = [self.net.logits(self.net(seq[s:s + 256], rat[s:s + 256])[:, -1]).cpu().numpy() for s in range(0, len(seq), 256)]
        return np.concatenate(out)


class BERT4Rec:

    def __init__(self, n_users, n_items, max_len=200, dim=64, n_blocks=2, n_heads=2, dropout=0.3, epochs=1100, batch=128,
                 lr=3e-3, seed=0, device="cuda", mask_p=0.3, last_p=0.5, use_rating=True, target_min_rating=4.0, like_thr=4.0):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        _seed(self.seed)
        dev, L, MASK = self.device, self.max_len, self.n_items + 1
        d = df.sort_values(["userId", "time_idx"])
        self.hist = {u: g.to_numpy() + 1 for u, g in d.groupby("userId").movieId}
        self.rats = {u: g.to_numpy() for u, g in d.groupby("userId").rating}
        self.net = _SASRecNet(self.n_items, L, self.dim, self.n_blocks, self.n_heads, self.dropout, self.use_rating, bidir=True).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        xs, rs, ok = [], [], []
        for u, s in self.hist.items():
            r = self.rats[u]
            for e in range(len(s), 0, -L):
                a = max(0, e - L); pad = L - (e - a)
                xs.append(np.pad(s[a:e], (pad, 0))); rs.append(np.pad(np.where(r[a:e] >= self.like_thr, 2, 1), (pad, 0)))
                ok.append(np.pad(r[a:e] >= (self.target_min_rating or 0), (pad, 0)))
        X = torch.as_tensor(np.stack(xs), device=dev); Rt = torch.as_tensor(np.stack(rs), device=dev)
        OK = torch.as_tensor(np.stack(ok), device=dev)
        self.net.train()
        for _ in range(self.epochs):
            for b in torch.randperm(len(X), device=dev).split(self.batch):
                x, rt, okb = X[b], Rt[b], OK[b]
                mk = (torch.rand(x.shape, device=dev) < self.mask_p) & (x > 0)
                mk[:, -1] |= torch.rand(len(x), device=dev) < self.last_p
                h = self.net(x.masked_fill(mk, MASK), rt.masked_fill(mk, 0))
                sel = mk & okb
                if not sel.any():
                    continue
                loss = F.cross_entropy(self.net.logits(h[sel]), x[sel] - 1)
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def score(self, users):
        self.net.eval()
        L, MASK = self.max_len, self.n_items + 1
        xs, rs = [], []
        for u in users:
            s = self.hist.get(u, np.zeros(0, dtype=np.int64))[-(L - 1):]
            r = np.where(self.rats[u] >= self.like_thr, 2, 1)[-(L - 1):] if u in self.rats else np.zeros(0, dtype=np.int64)
            xs.append(np.pad(np.append(s, MASK), (L - len(s) - 1, 0))); rs.append(np.pad(np.append(r, 0), (L - len(r) - 1, 0)))
        X = torch.as_tensor(np.stack(xs), device=self.device); R = torch.as_tensor(np.stack(rs), device=self.device)
        return np.concatenate([self.net.logits(self.net(X[i:i + 256], R[i:i + 256])[:, -1]).cpu().numpy() for i in range(0, len(X), 256)])
