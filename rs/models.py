import numpy as np
import scipy.sparse as sp


def interaction_matrix(df, n_users, n_items, min_rating=None):
    d = df if min_rating is None else df[df.rating >= min_rating]
    return sp.csr_matrix(
        (np.ones(len(d), dtype=np.float32), (d.userId.to_numpy(), d.movieId.to_numpy())),
        shape=(n_users, n_items),
    )


class Popularity:
    def __init__(self, n_users, n_items):
        self.n_users, self.n_items = n_users, n_items

    def fit(self, df):
        self.pop = np.bincount(df.movieId, minlength=self.n_items).astype(np.float32)
        return self

    def score(self, users):
        return np.tile(self.pop, (len(users), 1))


class EASE:

    def __init__(self, n_users, n_items, lam=500.0, min_rating=None, tau=None):
        self.n_users, self.n_items, self.lam, self.min_rating, self.tau = n_users, n_items, lam, min_rating, tau

    def fit(self, df):
        self.X = interaction_matrix(df, self.n_users, self.n_items, self.min_rating)
        if self.tau is not None:
            age = df.groupby("userId").time_idx.transform("max") - df.time_idx
            w = np.exp(-age.to_numpy() / self.tau).astype(np.float32)
            self.profile = sp.csr_matrix((w, (df.userId.to_numpy(), df.movieId.to_numpy())),
                                         shape=(self.n_users, self.n_items))
        G = (self.X.T @ self.X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = -P / np.diag(P)
        B[np.diag_indices_from(B)] = 0.0
        self.B = B.astype(np.float32)
        return self

    def score(self, users):
        X = self.X if self.tau is None else self.profile
        return np.asarray(X[users] @ self.B)


def _decay_profile(df, n_users, n_items, tau, like_thr=4.0, low_w=1.0, tau_rel=0.0, tau_cap=1e9):
    age = (df.groupby("userId").time_idx.transform("max") - df.time_idx).to_numpy()
    if tau is not None and tau_rel:
        tau = np.minimum(tau_cap, np.maximum(tau, tau_rel * df.groupby("userId").time_idx.transform("size").to_numpy()))
    w = np.ones(len(df), np.float32) if tau is None else np.exp(-age / tau).astype(np.float32)
    w = w * np.where(df.rating.to_numpy() >= like_thr, 1.0, low_w).astype(np.float32)
    return sp.csr_matrix((w, (df.userId.to_numpy(), df.movieId.to_numpy())), shape=(n_users, n_items))


class SLIST:

    def __init__(self, n_users, n_items, lam=200.0, alpha=0.5, tau=10.0, cuts=(0.5, 0.6, 0.7, 0.8), horizon=0.25, target_min_rating=None,
                 like_thr=4.0, low_w=1.0, x_min_rating=None, device="cuda:0", tau_rel=0.0, tau_cap=1e9):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _transition_pairs(self, df):
        rows_s, cols_s, vals_s, rows_t, cols_t = [], [], [], [], []
        r = 0
        d = df.sort_values(["userId", "time_idx"])
        for _, g in d.groupby("userId"):
            seq, rat = g.movieId.to_numpy(), g.rating.to_numpy()
            n = len(seq)
            for f in self.cuts:
                c = int(round(n * f))
                h = int(self.horizon) if self.horizon >= 1 else max(1, int(round(c * self.horizon)))
                if c < 1 or c + h > n:
                    continue
                age = np.arange(c - 1, -1, -1)
                rows_s.append(np.full(c, r)); cols_s.append(seq[:c]); vals_s.append(np.exp(-age / min(self.tau_cap, max(self.tau, self.tau_rel * c))) * np.where(rat[:c] >= self.like_thr, 1.0, self.low_w))
                fut = seq[c:c + h]
                if self.target_min_rating is not None:
                    fut = fut[rat[c:c + h] >= self.target_min_rating]
                rows_t.append(np.full(len(fut), r)); cols_t.append(fut)
                r += 1
        S = sp.csr_matrix((np.concatenate(vals_s).astype(np.float32), (np.concatenate(rows_s), np.concatenate(cols_s))),
                          shape=(r, self.n_items))
        T = sp.csr_matrix((np.ones(sum(map(len, rows_t)), np.float32), (np.concatenate(rows_t), np.concatenate(cols_t))),
                          shape=(r, self.n_items))
        return S, T

    def fit(self, df):
        X = interaction_matrix(df, self.n_users, self.n_items, self.x_min_rating)
        G = np.zeros((self.n_items, self.n_items))
        R = np.zeros((self.n_items, self.n_items))
        if self.alpha > 0:
            XtX = (X.T @ X).toarray().astype(np.float64)
            G += self.alpha * XtX
            R += self.alpha * XtX
        if self.alpha < 1:
            S, T = self._transition_pairs(df)
            G += (1 - self.alpha) * (S.T @ S).toarray()
            R += (1 - self.alpha) * (S.T @ T).toarray()
        G[np.diag_indices_from(G)] += self.lam
        import torch
        Gt = torch.as_tensor(G, device=self.device); del G
        P = torch.linalg.inv(Gt); del Gt
        Q = P @ torch.as_tensor(R, device=self.device); del R
        B = Q - P * (torch.diagonal(Q) / torch.diagonal(P))
        B.fill_diagonal_(0.0)
        self.B = B.float().cpu().numpy()
        del P, Q, B; torch.cuda.empty_cache()
        self.profile = _decay_profile(df, self.n_users, self.n_items, self.tau, self.like_thr, self.low_w, self.tau_rel, self.tau_cap)
        return self

    def score(self, users):
        return np.asarray(self.profile[users] @ self.B)
