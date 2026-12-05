import numpy as np
import torch
import torch.nn.functional as F


class LightGCN:
    def __init__(self, n_users, n_items, dim=64, layers=3, epochs=300, batch=4096, lr=1e-3, reg=1e-4, seed=0,
                 device="cuda", min_rating=4.0, loss="bpr", n_neg=1):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _prop(self):
        e = torch.cat([self.U, self.I]); out = [e]
        for _ in range(self.layers):
            e = torch.sparse.mm(self.A, e); out.append(e)
        e = torch.stack(out).mean(0)
        return e[:self.n_users], e[self.n_users:]

    def fit(self, df):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        dev = self.device
        d = df if self.min_rating is None else df[df.rating >= self.min_rating]
        u = torch.as_tensor(d.userId.to_numpy(), device=dev); i = torch.as_tensor(d.movieId.to_numpy(), device=dev)
        n = self.n_users + self.n_items
        idx = torch.stack([torch.cat([u, i + self.n_users]), torch.cat([i + self.n_users, u])])
        deg = torch.zeros(n, device=dev).index_add_(0, idx[0], torch.ones(idx.size(1), device=dev)).clamp(min=1)
        val = 1 / (deg[idx[0]] * deg[idx[1]]).sqrt()
        self.A = torch.sparse_coo_tensor(idx, val, (n, n)).coalesce()
        self.U = torch.nn.Parameter(torch.randn(self.n_users, self.dim, device=dev) * 0.1)
        self.I = torch.nn.Parameter(torch.randn(self.n_items, self.dim, device=dev) * 0.1)
        opt = torch.optim.Adam([self.U, self.I], lr=self.lr)
        seen = torch.zeros(self.n_users, self.n_items, dtype=torch.bool, device=dev); seen[u, i] = True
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
                    loss = F.cross_entropy(torch.cat([pos, neg], 1), torch.zeros(len(b), dtype=torch.long, device=dev))
                loss = loss + self.reg * (self.U[bu].pow(2).sum() + self.I[bi].pow(2).sum() + self.I[bj].pow(2).sum()) / len(b)
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def score(self, users):
        eu, ei = self._prop()
        return (eu[torch.as_tensor(users, device=self.device)] @ ei.T).cpu().numpy()
