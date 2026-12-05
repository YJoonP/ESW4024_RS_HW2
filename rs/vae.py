import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultVAE:
    def __init__(self, n_users, n_items, hidden=600, latent=200, dropout=0.5, beta=0.2, epochs=300, batch=128,
                 lr=1e-3, wd=0.0, seed=0, device="cuda", target_min_rating=4.0, low_w=0.5, tau_rel=0.0, neg=0.0, neg_thr=2.5):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _mats(self, df):
        u, i, r = df.userId.to_numpy(), df.movieId.to_numpy(), df.rating.to_numpy()
        X = torch.zeros(self.n_users, self.n_items)
        w = np.where(r >= 4.0, 1.0, self.low_w)
        if self.neg: w = np.where(r <= self.neg_thr, -self.neg, w)
        if self.tau_rel:
            n = df.groupby("userId").time_idx.transform("size").to_numpy()
            age = df.groupby("userId").time_idx.transform("max").to_numpy() - df.time_idx.to_numpy()
            w = w * np.exp(-age / np.maximum(5.0, self.tau_rel * n))
        X[u, i] = torch.as_tensor(w, dtype=torch.float32)
        T = torch.zeros(self.n_users, self.n_items)
        k = r >= self.target_min_rating if self.target_min_rating is not None else np.ones(len(r), bool)
        T[u[k], i[k]] = 1.0
        return X, T

    def fit(self, df):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        dev = self.device
        X, T = self._mats(df)
        self.X = X.to(dev); T = T.to(dev)
        self.enc = nn.Sequential(nn.Linear(self.n_items, self.hidden), nn.Tanh(), nn.Linear(self.hidden, 2 * self.latent)).to(dev)
        self.dec = nn.Sequential(nn.Linear(self.latent, self.hidden), nn.Tanh(), nn.Linear(self.hidden, self.n_items)).to(dev)
        opt = torch.optim.Adam(list(self.enc.parameters()) + list(self.dec.parameters()), lr=self.lr, weight_decay=self.wd)
        rows = torch.nonzero(T.sum(1) > 0).squeeze(1)
        steps, total = 0, self.epochs * (len(rows) // self.batch + 1)
        for _ in range(self.epochs):
            for b in rows[torch.randperm(len(rows), device=dev)].split(self.batch):
                x = F.dropout(F.normalize(self.X[b]), self.dropout, True)
                mu, logvar = self.enc(x).chunk(2, -1)
                z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
                nll = -(F.log_softmax(self.dec(z), -1) * T[b]).sum(-1).mean()
                kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1)).mean()
                loss = nll + self.beta * min(1.0, steps / (0.5 * total)) * kl
                opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        return self

    @torch.no_grad()
    def score(self, users):
        self.enc.eval(); self.dec.eval()
        mu = self.enc(F.normalize(self.X[torch.as_tensor(users, device=self.device)])).chunk(2, -1)[0]
        return self.dec(mu).cpu().numpy()
