import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def swish(x):
    return x * torch.sigmoid(x)


def log_norm_pdf(x, mu, logvar):
    return -0.5 * (logvar + np.log(2 * np.pi) + (x - mu).pow(2) / logvar.exp())


class Encoder(nn.Module):
    def __init__(self, hidden, latent, n_in, eps=1e-1):
        super().__init__()
        self.fc = nn.ModuleList([nn.Linear(n_in, hidden)] + [nn.Linear(hidden, hidden) for _ in range(4)])
        self.ln = nn.ModuleList([nn.LayerNorm(hidden, eps=eps) for _ in range(5)])
        self.mu, self.logvar = nn.Linear(hidden, latent), nn.Linear(hidden, latent)

    def forward(self, x, drop):
        x = F.dropout(F.normalize(x), drop, self.training)
        hs, h = [], None
        for k, (fc, ln) in enumerate(zip(self.fc, self.ln)):
            z = fc(x if k == 0 else h) + (sum(hs) if hs else 0)
            h = ln(swish(z)); hs.append(h)
        return self.mu(h), self.logvar(h)


class Prior(nn.Module):
    def __init__(self, hidden, latent, n_in, mix=(3 / 20, 3 / 4, 1 / 10)):
        super().__init__()
        self.mix = mix
        self.mu_prior = nn.Parameter(torch.zeros(1, latent), requires_grad=False)
        self.logvar_prior = nn.Parameter(torch.zeros(1, latent), requires_grad=False)
        self.logvar_unif = nn.Parameter(torch.full((1, latent), 10.0), requires_grad=False)
        self.old = Encoder(hidden, latent, n_in)
        self.old.requires_grad_(False)

    def forward(self, x, z):
        mu, logvar = self.old(x, 0)
        g = [log_norm_pdf(z, self.mu_prior, self.logvar_prior) + np.log(self.mix[0]),
             log_norm_pdf(z, mu, logvar) + np.log(self.mix[1]),
             log_norm_pdf(z, self.mu_prior, self.logvar_unif) + np.log(self.mix[2])]
        return torch.logsumexp(torch.stack(g, -1), -1)


class RecVAE:
    def __init__(self, n_users, n_items, hidden=600, latent=200, gamma=0.005, dropout=0.5, epochs=50, enc_epochs=3,
                 batch=128, lr=5e-4, seed=0, device="cuda", target_min_rating=4.0, low_w=0.5, neg=0.0, neg_thr=2.5):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        dev = self.device
        u, i, r = df.userId.to_numpy(), df.movieId.to_numpy(), df.rating.to_numpy()
        X = torch.zeros(self.n_users, self.n_items); X[u, i] = torch.as_tensor(np.where(r >= 4.0, 1.0, np.where((r <= self.neg_thr) & (self.neg > 0), -self.neg, self.low_w)), dtype=torch.float32)
        T = torch.zeros(self.n_users, self.n_items); k = r >= self.target_min_rating; T[u[k], i[k]] = 1.0
        self.X, T = X.to(dev), T.to(dev)
        self.enc = Encoder(self.hidden, self.latent, self.n_items).to(dev)
        self.prior = Prior(self.hidden, self.latent, self.n_items).to(dev)
        self.dec = nn.Linear(self.latent, self.n_items).to(dev)
        oe = torch.optim.Adam(self.enc.parameters(), lr=self.lr)
        od = torch.optim.Adam(self.dec.parameters(), lr=self.lr)
        rows = torch.nonzero(T.sum(1) > 0).squeeze(1)

        def step(opt, drop):
            for b in rows[torch.randperm(len(rows), device=dev)].split(self.batch):
                x, t = self.X[b], T[b]
                mu, logvar = self.enc(x, drop)
                z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.enc.training else mu
                ll = (F.log_softmax(self.dec(z), -1) * t).sum(-1).mean()
                kl_w = self.gamma * t.sum(-1)
                kld = ((log_norm_pdf(z, mu, logvar) - self.prior(x, z)).sum(-1) * kl_w).mean()
                loss = -(ll - kld)
                opt.zero_grad(); loss.backward(); opt.step()

        for _ in range(self.epochs):
            self.enc.train()
            for _ in range(self.enc_epochs):
                step(oe, self.dropout)
            self.prior.old.load_state_dict(self.enc.state_dict())
            step(od, 0.0)
        return self

    @torch.no_grad()
    def score(self, users):
        self.enc.eval()
        mu, _ = self.enc(self.X[torch.as_tensor(users, device=self.device)], 0)
        return self.dec(mu).cpu().numpy()
