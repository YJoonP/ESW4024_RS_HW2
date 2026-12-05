"""NGCF (Wang et al., SIGIR 2019): GCN layers with feature transforms, bi-interaction term and LeakyReLU; layer outputs concatenated."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from rs.gcn import LightGCN


class NGCF(LightGCN):
    def __init__(self, n_users, n_items, mess_drop=0.1, **kw):
        super().__init__(n_users, n_items, **kw)
        self.mess_drop = mess_drop

    def _prop(self):
        e = torch.cat([self.U, self.I]); outs = [e]
        for W1, W2 in zip(self.W1, self.W2):
            side = torch.sparse.mm(self.A, e)
            e = F.leaky_relu(W1(side + e) + W2(side * e), 0.2)
            e = F.dropout(e, self.mess_drop, self.training_)
            outs.append(F.normalize(e, dim=-1))
        e = torch.cat(outs, -1)
        return e[:self.n_users], e[self.n_users:]

    def fit(self, df):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        dev = self.device
        d = df if self.min_rating is None else df[df.rating >= self.min_rating]
        u = torch.as_tensor(d.userId.to_numpy(), device=dev); i = torch.as_tensor(d.movieId.to_numpy(), device=dev)
        n = self.n_users + self.n_items
        idx = torch.stack([torch.cat([u, i + self.n_users]), torch.cat([i + self.n_users, u])])
        deg = torch.zeros(n, device=dev).index_add_(0, idx[0], torch.ones(idx.size(1), device=dev)).clamp(min=1)
        self.A = torch.sparse_coo_tensor(idx, 1 / (deg[idx[0]] * deg[idx[1]]).sqrt(), (n, n)).coalesce()
        self.U = nn.Parameter(torch.randn(self.n_users, self.dim, device=dev) * 0.1)
        self.I = nn.Parameter(torch.randn(self.n_items, self.dim, device=dev) * 0.1)
        self.W1 = nn.ModuleList([nn.Linear(self.dim, self.dim) for _ in range(self.layers)]).to(dev)
        self.W2 = nn.ModuleList([nn.Linear(self.dim, self.dim) for _ in range(self.layers)]).to(dev)
        opt = torch.optim.Adam([self.U, self.I] + list(self.W1.parameters()) + list(self.W2.parameters()), lr=self.lr)
        seen = torch.zeros(self.n_users, self.n_items, dtype=torch.bool, device=dev); seen[u, i] = True
        self.training_ = True
        for _ in range(self.epochs):
            for b in torch.randperm(len(u), device=dev).split(self.batch):
                eu, ei = self._prop()
                bu, bi = u[b], i[b]
                bj = torch.randint(0, self.n_items, (len(b), self.n_neg), device=dev)
                pos = (eu[bu] * ei[bi]).sum(-1, keepdim=True); neg = (eu[bu][:, None] * ei[bj]).sum(-1)
                neg = neg.masked_fill(seen[bu[:, None], bj], -1e4)
                if self.loss == "bpr":
                    loss = F.softplus(neg - pos).mean()
                else:
                    loss = F.cross_entropy(torch.cat([pos, neg], 1) / 0.2, torch.zeros(len(b), dtype=torch.long, device=dev))
                loss = loss + self.reg * (self.U[bu].pow(2).sum() + self.I[bi].pow(2).sum() + self.I[bj].pow(2).sum()) / len(b)
                opt.zero_grad(); loss.backward(); opt.step()
        self.training_ = False
        return self
