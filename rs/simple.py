import numpy as np
import scipy.sparse as sp


def _mat(df, n_users, n_items, min_rating):
    d = df if min_rating is None else df[df.rating >= min_rating]
    return sp.csr_matrix((np.ones(len(d), np.float32), (d.userId.to_numpy(), d.movieId.to_numpy())), shape=(n_users, n_items))


class RP3beta:
    def __init__(self, n_users, n_items, alpha=1.0, beta=0.6, min_rating=4.0, topk=100):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        X = _mat(df, self.n_users, self.n_items, self.min_rating)
        Pui = sp.diags(1 / np.maximum(X.sum(1).A1, 1)) @ X
        Piu = sp.diags(1 / np.maximum(X.sum(0).A1, 1)) @ X.T
        if self.alpha != 1.0:
            Pui.data **= self.alpha; Piu.data **= self.alpha
        W = (Piu @ Pui).toarray()
        W /= np.maximum(X.sum(0).A1, 1)[None, :] ** self.beta
        np.fill_diagonal(W, 0)
        if self.topk:
            thr = -np.partition(-W, self.topk, axis=1)[:, self.topk][:, None]
            W[W < thr] = 0
        self.W, self.X = W.astype(np.float32), X
        return self

    def score(self, users):
        return np.asarray(self.X[users] @ self.W)


class UserKNN:
    def __init__(self, n_users, n_items, k=50, min_rating=4.0, shrink=10.0, idf=True):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        X = _mat(df, self.n_users, self.n_items, self.min_rating)
        Xw = X @ sp.diags(np.log(self.n_users / np.maximum(X.sum(0).A1, 1))) if self.idf else X
        num = (Xw @ X.T).toarray()
        nrm = np.sqrt(np.maximum(Xw.multiply(X).sum(1).A1, 1e-9))
        S = num / (nrm[:, None] * nrm[None, :] + self.shrink)
        np.fill_diagonal(S, 0)
        thr = -np.partition(-S, self.k, axis=1)[:, self.k][:, None]
        S[S < thr] = 0
        self.S, self.X = S.astype(np.float32), X
        return self

    def score(self, users):
        return np.asarray(self.S[users] @ self.X.toarray())
