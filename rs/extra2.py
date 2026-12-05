import numpy as np
import torch
import torch.nn as nn
from rs.neural import SASRec


class _GRUNet(nn.Module):
    def __init__(self, n_items, max_len, dim, n_blocks, n_heads, dropout, use_rating=False):
        super().__init__()
        self.n_items = n_items
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.rat = nn.Embedding(3, dim, padding_idx=0) if use_rating else None
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(dim, dim, n_blocks, batch_first=True, dropout=dropout if n_blocks > 1 else 0.0)
        self.norm = nn.LayerNorm(dim)

    def forward(self, seq, rat=None):
        h = self.item(seq)
        if self.rat is not None:
            h = h + self.rat(rat)
        return self.norm(self.drop(self.gru(self.drop(h))[0]))

    def logits(self, h):
        return h @ self.item.weight[1:self.n_items + 1].T


class GRU4Rec(SASRec):
    Net = _GRUNet


class IALS:
    def __init__(self, n_users, n_items, dim=128, alpha=20.0, reg=20.0, iters=15, low_w=0.5, seed=0, device="cuda", tau_rel=0.0):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        torch.manual_seed(self.seed); dev = self.device
        u, i, r = df.userId.to_numpy(), df.movieId.to_numpy(), df.rating.to_numpy()
        w = np.where(r >= 4.0, 1.0, self.low_w)
        if self.tau_rel:
            n = df.groupby("userId").time_idx.transform("size").to_numpy(); age = df.groupby("userId").time_idx.transform("max").to_numpy() - df.time_idx.to_numpy()
            w = w * np.exp(-age / np.maximum(5.0, self.tau_rel * n))
        Wm = torch.zeros(self.n_users, self.n_items, device=dev, dtype=torch.float64); Wm[u, i] = torch.as_tensor(w, device=dev)
        P = (Wm > 0).double(); C = self.alpha * Wm
        U = torch.randn(self.n_users, self.dim, device=dev, dtype=torch.float64) * 0.01; V = torch.randn(self.n_items, self.dim, device=dev, dtype=torch.float64) * 0.01
        I = self.reg * torch.eye(self.dim, device=dev, dtype=torch.float64)

        def solve(Y, C, P):
            YtY = Y.T @ Y; out = []
            for s in range(0, C.shape[0], 512):
                c = C[s:s + 512]; A = YtY[None] + torch.einsum("bn,nd,ne->bde", c, Y, Y) + I[None]
                out.append(torch.linalg.solve(A, (((1 + c) * P[s:s + 512]) @ Y).unsqueeze(-1)).squeeze(-1))
            return torch.cat(out)
        for _ in range(self.iters):
            U = solve(V, C, P); V = solve(U, C.T.contiguous(), P.T.contiguous())
        self.U, self.V = U, V
        return self

    def score(self, users):
        return (self.U[torch.as_tensor(users, device=self.device)] @ self.V.T).float().cpu().numpy()


class SeqRules:
    def __init__(self, n_users, n_items, lam=10.0, back=0.0, tau=10.0, tau_rel=0.0, low_w=0.5, a=0.5, b=0.5, shrink=5.0, device="cuda"):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        dev = self.device
        u, i, t, r = df.userId.to_numpy(), df.movieId.to_numpy(), df.time_idx.to_numpy(), df.rating.to_numpy()
        R = torch.zeros(self.n_items, self.n_items, device=dev)
        lw = np.where(r >= 4.0, 1.0, self.low_w)
        for v, g in df.groupby("userId").indices.items():
            it = torch.as_tensor(i[g], device=dev); p = torch.as_tensor(t[g], dtype=torch.float32, device=dev); d = p[None, :] - p[:, None]
            K = torch.exp(-d.abs() / self.lam) * torch.where(d > 0, 1.0, self.back); K.fill_diagonal_(0)
            l = torch.as_tensor(lw[g], dtype=torch.float32, device=dev)
            R[it[:, None], it[None, :]] += K * l[None, :] * l[:, None]
        pop = torch.as_tensor(np.bincount(i, minlength=self.n_items), dtype=torch.float32, device=dev)
        self.R = R / ((pop + self.shrink)[:, None] ** self.a * (pop + self.shrink)[None, :] ** self.b)
        n = np.bincount(u, minlength=self.n_users).astype(np.float32); age = n[u] - 1 - t
        W = torch.zeros(self.n_users, self.n_items, device=dev)
        W[u, i] = torch.as_tensor(np.exp(-age / np.maximum(self.tau, self.tau_rel * n[u])) * lw, dtype=torch.float32, device=dev)
        self.W = W
        return self

    def score(self, users):
        return (self.W[torch.as_tensor(users, device=self.device)] @ self.R).cpu().numpy()


class FutureKNN:
    def __init__(self, n_users, n_items, k=200, cuts=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8), horizon=0.25, tau_rel=0.15, low_w=0.5, sim_pow=2.0,
                 idf=0.0, mix=0.5, device="cuda"):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _bags(self, cut):
        pos, L = self.pos, self.like
        seen = (pos >= 0) & (pos < cut[:, None])
        base = torch.where(L > 0, 1.0, self.low_w) * seen * self.iw[None, :]
        age = (cut[:, None] - 1 - pos).clamp(min=0)
        rec = base * torch.exp(-age / (self.tau_rel * cut[:, None]).clamp(min=3.0))
        nz = lambda x: x / x.norm(dim=1, keepdim=True).clamp(min=1e-9)
        return torch.cat([(1 - self.mix) ** 0.5 * nz(base), self.mix ** 0.5 * nz(rec)], 1), seen

    def fit(self, df):
        dev = self.device
        u, i = df.userId.to_numpy(), df.movieId.to_numpy()
        pos = -torch.ones(self.n_users, self.n_items); pos[u, i] = torch.as_tensor(df.time_idx.to_numpy(), dtype=torch.float32)
        like = torch.zeros(self.n_users, self.n_items); like[u, i] = torch.as_tensor((df.rating.to_numpy() >= 4.0).astype(np.float32))
        self.pos, self.like = pos.to(dev), like.to(dev)
        self.n = (self.pos >= 0).sum(1).float()
        pop = torch.as_tensor(np.bincount(i, minlength=self.n_items), dtype=torch.float32, device=dev)
        self.iw = (np.log(self.n_users) - torch.log(pop.clamp(min=1))).clamp(min=0.1) ** self.idf if self.idf else torch.ones(self.n_items, device=dev)
        return self

    @torch.no_grad()
    def score(self, users):
        dev = self.device; U = torch.as_tensor(users, device=dev)
        q, _ = self._bags(self.n); q = q[U]
        out = torch.zeros(len(users), self.n_items, device=dev); sims, futs = [], []
        for c in self.cuts:
            cut = (c * self.n).floor().clamp(min=3); end = (cut * (1 + self.horizon)).ceil().clamp(min=cut + 2)
            P, _ = self._bags(cut)
            Fm = ((self.pos >= cut[:, None]) & (self.pos < end[:, None])).float() * self.like
            s = q @ P.T; s[torch.arange(len(users)), U] = 0
            sims.append(s); futs.append(Fm)
        S = torch.cat(sims, 1)
        th = S.topk(min(self.k, S.shape[1]), 1).values[:, -1:]
        S = torch.where(S >= th, S, torch.zeros_like(S)).pow(self.sim_pow)
        nu = self.n_users
        for j, Fm in enumerate(futs):
            out += S[:, j * nu:(j + 1) * nu] @ Fm
        return out.cpu().numpy()
