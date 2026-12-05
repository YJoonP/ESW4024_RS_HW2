"""EASE on liked items (rating >= 4) with low ratings fed as negative input (same as exp/gen_en.py ease_neg), parametrized."""
import numpy as np, torch

class EASENeg:
    def __init__(self, n_users, n_items, lam=100.0, neg_w=1.0, neg_thr=2.5, low_in=0.0, seed=0, device="cuda"):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        dev = self.device; u, i, r = df.userId.to_numpy(), df.movieId.to_numpy(), df.rating.to_numpy()
        L = torch.zeros(self.n_users, self.n_items, device=dev, dtype=torch.float64); L[u[r >= 4], i[r >= 4]] = 1
        G = L.T @ L; G += self.lam * torch.eye(self.n_items, device=dev, dtype=torch.float64)
        P = torch.linalg.inv(G); B = P / (-torch.diag(P)); B.fill_diagonal_(0); self.B = B
        X = L.clone(); X[u[r <= self.neg_thr], i[r <= self.neg_thr]] = -self.neg_w
        if self.low_in:
            m = (r > self.neg_thr) & (r < 4); X[u[m], i[m]] = self.low_in
        self.X = X; return self

    def score(self, users):
        return (self.X[torch.as_tensor(users, device=self.device)] @ self.B).float().cpu().numpy()
