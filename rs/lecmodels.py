"""Course models not yet in the pool: Mult-DAE, SLIM (GPU FISTA), FISM (softmax variant)."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F


def _mats(df, nu, ni, low_w=0.5, neg=0.0, thr=2.5):
    u, i, r = df.userId.to_numpy(), df.movieId.to_numpy(), df.rating.to_numpy()
    X = torch.zeros(nu, ni); w = np.where(r >= 4.0, 1.0, low_w)
    if neg: w = np.where(r <= thr, -neg, w)
    X[u, i] = torch.as_tensor(w, dtype=torch.float32)
    T = torch.zeros(nu, ni); k = r >= 4.0; T[u[k], i[k]] = 1.0
    return X, T


class MultDAE:
    def __init__(self, n_users, n_items, hidden=600, dropout=0.5, epochs=300, batch=128, lr=1e-3, wd=0.0, seed=0, device="cuda", low_w=0.5):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        torch.manual_seed(self.seed); dev = self.device
        X, T = _mats(df, self.n_users, self.n_items, self.low_w); self.X = X.to(dev); T = T.to(dev)
        self.net = nn.Sequential(nn.Linear(self.n_items, self.hidden), nn.Tanh(), nn.Linear(self.hidden, self.n_items)).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        rows = torch.nonzero(T.sum(1) > 0).squeeze(1)
        for _ in range(self.epochs):
            for b in rows[torch.randperm(len(rows), device=dev)].split(self.batch):
                x = F.dropout(F.normalize(self.X[b]), self.dropout, True)
                loss = -(F.log_softmax(self.net(x), -1) * T[b]).sum(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def score(self, users):
        self.net.eval()
        return self.net(F.normalize(self.X[torch.as_tensor(users, device=self.device)])).cpu().numpy()


class SLIM:
    """min 0.5||X - XW||^2 + 0.5 l2 ||W||^2 + l1 |W|_1, W >= 0, diag(W) = 0; FISTA on G = X^T X (liked)."""
    def __init__(self, n_users, n_items, l1=1.0, l2=50.0, iters=300, seed=0, device="cuda", neg=1.0):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        dev = self.device
        u, i, r = df.userId.to_numpy(), df.movieId.to_numpy(), df.rating.to_numpy()
        L = torch.zeros(self.n_users, self.n_items, device=dev); L[u[r >= 4], i[r >= 4]] = 1
        G = L.T @ L
        v = torch.randn(self.n_items, 1, device=dev)
        for _ in range(50): v = G @ v; v = v / v.norm()
        Lip = (v.T @ G @ v).item() + self.l2
        W = torch.zeros_like(G); Y = W.clone(); t = 1.0
        eye = torch.eye(self.n_items, device=dev, dtype=torch.bool)
        for _ in range(self.iters):
            grad = G @ Y - G + self.l2 * Y
            Wn = (Y - grad / Lip - self.l1 / Lip).clamp(min=0).masked_fill(eye, 0)
            tn = (1 + (1 + 4 * t * t) ** 0.5) / 2
            Y = Wn + ((t - 1) / tn) * (Wn - W); W, t = Wn, tn
        self.W = W
        if self.neg: L[u[r <= 2.5], i[r <= 2.5]] = -self.neg
        self.L = L
        return self

    @torch.no_grad()
    def score(self, users):
        return (self.L[torch.as_tensor(users, device=self.device)] @ self.W).cpu().numpy()


class FISM:
    """score(u,i) = b_i + n_u^-alpha * sum_{j in R_u} x_uj p_j . q_i; trained by holding out a share of liked items (softmax CE)."""
    def __init__(self, n_users, n_items, dim=64, alpha=0.5, hold=0.2, epochs=300, batch=128, lr=1e-3, wd=0.0, dropout=0.2, seed=0, device="cuda", low_w=0.5):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        torch.manual_seed(self.seed); dev = self.device
        X, T = _mats(df, self.n_users, self.n_items, self.low_w); self.X = X.to(dev); T = T.to(dev)
        self.P = nn.Parameter(torch.randn(self.n_items, self.dim, device=dev) * 0.05)
        self.Q = nn.Parameter(torch.randn(self.n_items, self.dim, device=dev) * 0.05)
        self.b = nn.Parameter(torch.zeros(self.n_items, device=dev))
        opt = torch.optim.Adam([self.P, self.Q, self.b], lr=self.lr, weight_decay=self.wd)
        rows = torch.nonzero(T.sum(1) > 1).squeeze(1)
        for _ in range(self.epochs):
            for bu in rows[torch.randperm(len(rows), device=dev)].split(self.batch):
                x, t = self.X[bu], T[bu]
                h = (torch.rand_like(t) < self.hold) & (t > 0)
                xin = x.masked_fill(h, 0)
                xin = F.dropout(xin, self.dropout, True)
                n = (xin != 0).float().sum(1, keepdim=True).clamp(min=1)
                z = (xin @ self.P) / n.pow(self.alpha)
                lg = (z @ self.Q.T + self.b).masked_fill(xin != 0, -1e9)
                tg = h.float(); ok = tg.sum(1) > 0
                loss = -((F.log_softmax(lg, -1) * tg).sum(-1)[ok] / tg.sum(-1)[ok]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def score(self, users):
        x = self.X[torch.as_tensor(users, device=self.device)]
        n = (x != 0).float().sum(1, keepdim=True).clamp(min=1)
        return (((x @ self.P) / n.pow(self.alpha)) @ self.Q.T + self.b).cpu().numpy()
