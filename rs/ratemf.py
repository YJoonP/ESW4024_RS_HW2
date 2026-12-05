"""Explicit-rating members for the reranker.
mode="mse": biased MF regressing the rating (score = predicted rating).
mode="like": biased logistic MF on observed pairs, label rating >= 4 (score = logit of liking if watched)."""
import numpy as np
import torch


class RatingMF:
    def __init__(self, n_users, n_items, dim=64, reg=0.05, reg_b=0.01, epochs=300, lr=1e-2, seed=0, device="cuda", mode="mse"):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        torch.manual_seed(self.seed); dev = self.device
        u = torch.as_tensor(df.userId.to_numpy(), device=dev); i = torch.as_tensor(df.movieId.to_numpy(), device=dev)
        r = torch.as_tensor(df.rating.to_numpy(), device=dev, dtype=torch.float32)
        y = (r >= 4).float() if self.mode == "like" else r
        mu = y.mean()
        mu = torch.log(mu / (1 - mu)) if self.mode == "like" else mu
        P = torch.nn.Parameter(torch.randn(self.n_users, self.dim, device=dev) * 0.01)
        Q = torch.nn.Parameter(torch.randn(self.n_items, self.dim, device=dev) * 0.01)
        bu = torch.nn.Parameter(torch.zeros(self.n_users, device=dev)); bi = torch.nn.Parameter(torch.zeros(self.n_items, device=dev))
        opt = torch.optim.Adam([P, Q, bu, bi], lr=self.lr)
        for _ in range(self.epochs):
            pred = (P[u] * Q[i]).sum(1) + bu[u] + bi[i] + mu
            if self.mode == "like": loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, y)
            else: loss = ((pred - y) ** 2).mean()
            loss = loss + self.reg * ((P[u] ** 2).sum(1) + (Q[i] ** 2).sum(1)).mean() + self.reg_b * ((bu[u] ** 2) + (bi[i] ** 2)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        self.P, self.Q, self.bu, self.bi, self.mu = P.detach(), Q.detach(), bu.detach(), bi.detach(), mu
        return self

    def score(self, users):
        uu = torch.as_tensor(users, device=self.device)
        return (self.P[uu] @ self.Q.T + self.bu[uu, None] + self.bi[None] + self.mu).float().cpu().numpy()
