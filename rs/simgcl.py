"""XSimGCL-style LightGCN: uniform-noise perturbed propagation + cross-layer InfoNCE (Yu et al., XSimGCL)."""
import numpy as np
import torch
import torch.nn.functional as F
from rs.gcn import LightGCN


class SimGCL(LightGCN):
    def __init__(self, n_users, n_items, eps=0.1, cl_w=0.2, tau=0.2, l_star=1, **kw):
        super().__init__(n_users, n_items, **kw)
        self.eps, self.cl_w, self.tau, self.l_star = eps, cl_w, tau, l_star

    def _prop_n(self, noise):
        e = torch.cat([self.U, self.I]); outs, cl = [], None
        for l in range(self.layers):
            e = torch.sparse.mm(self.A, e)
            if noise:
                e = e + torch.sign(e) * F.normalize(torch.rand_like(e), dim=-1) * self.eps
            outs.append(e)
            if l == self.l_star - 1: cl = e
        f = torch.stack(outs).mean(0)
        nu = self.n_users
        return f[:nu], f[nu:], cl[:nu], cl[nu:]

    def _prop(self):
        eu, ei, _, _ = self._prop_n(False); return eu, ei

    def _nce(self, a, b):
        a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
        lg = a @ b.T / self.tau
        return F.cross_entropy(lg, torch.arange(len(a), device=a.device))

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
                eu, ei, cu, ci = self._prop_n(True)
                bu, bi = u[b], i[b]
                bj = torch.randint(0, self.n_items, (len(b), self.n_neg), device=dev)
                pos = (eu[bu] * ei[bi]).sum(-1, keepdim=True); neg = (eu[bu][:, None] * ei[bj]).sum(-1)
                neg = neg.masked_fill(seen[bu[:, None], bj], -1e4)
                if self.loss == "bpr":
                    loss = F.softplus(neg - pos).mean()
                else:
                    loss = F.cross_entropy(torch.cat([pos, neg], 1), torch.zeros(len(b), dtype=torch.long, device=dev))
                uu, ii = torch.unique(bu), torch.unique(bi)
                loss = loss + self.cl_w * (self._nce(eu[uu], cu[uu]) + self._nce(ei[ii], ci[ii]))
                loss = loss + self.reg * (self.U[bu].pow(2).sum() + self.I[bi].pow(2).sum() + self.I[bj].pow(2).sum()) / len(b)
                opt.zero_grad(); loss.backward(); opt.step()
        return self
