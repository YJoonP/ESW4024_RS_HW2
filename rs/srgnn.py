"""SR-GNN (Wu et al., AAAI 2019) on per-user windows: graph of the last W items, gated GNN, attention readout.
Trained at every position to predict liked items among the next `horizon` positions (softmax CE)."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F


def _graph(win, W):
    """win: item ids (+1, no padding). Returns nodes[W], alias[W], A_in[W,W], A_out[W,W], last alias."""
    nodes = np.zeros(W, np.int64); alias = np.zeros(W, np.int64)
    uniq = list(dict.fromkeys(win.tolist())); idx = {x: k for k, x in enumerate(uniq)}
    nodes[:len(uniq)] = uniq
    A = np.zeros((W, W), np.float32)
    for a, b in zip(win[:-1], win[1:]): A[idx[a], idx[b]] = 1.0
    out = A / np.maximum(A.sum(1, keepdims=True), 1); inn = (A / np.maximum(A.sum(0, keepdims=True), 1)).T
    al = np.array([idx[x] for x in win]); alias[W - len(al):] = al
    return nodes, alias, inn, out, idx[win[-1]], len(al)


class _Net(nn.Module):
    def __init__(self, ni, dim, steps, dropout):
        super().__init__()
        self.emb = nn.Embedding(ni + 1, dim, padding_idx=0)
        self.w_in = nn.Linear(dim, dim); self.w_out = nn.Linear(dim, dim)
        self.gru = nn.GRUCell(2 * dim, dim)
        self.l1 = nn.Linear(dim, dim); self.l2 = nn.Linear(dim, dim); self.q = nn.Linear(dim, 1, bias=False)
        self.l3 = nn.Linear(2 * dim, dim)
        self.steps, self.drop = steps, nn.Dropout(dropout)
        nn.init.normal_(self.emb.weight, std=0.05)

    def forward(self, nodes, alias, A_in, A_out, last, ln):
        B, W = nodes.shape
        h = self.drop(self.emb(nodes))
        for _ in range(self.steps):
            a = torch.cat([A_in @ self.w_in(h), A_out @ self.w_out(h)], -1)
            h = self.gru(a.reshape(B * W, -1), h.reshape(B * W, -1)).reshape(B, W, -1)
        seq = h.gather(1, alias[..., None].expand(-1, -1, h.size(-1)))
        mask = (torch.arange(W, device=nodes.device)[None, :] >= (W - ln)[:, None]).float()
        hl = h[torch.arange(B, device=nodes.device), last]
        al = self.q(torch.sigmoid(self.l1(hl)[:, None, :] + self.l2(seq))).squeeze(-1) * mask
        sg = (al[..., None] * seq).sum(1)
        return self.l3(torch.cat([hl, sg], -1))

    def logits(self, s):
        return s @ self.emb.weight[1:].T


class SRGNN:
    def __init__(self, n_users, n_items, dim=64, window=20, steps=1, horizon=5, epochs=30, batch=512, lr=1e-3, wd=0.0,
                 dropout=0.2, seed=0, device="cuda", like_thr=4.0):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _batch(self, wins):
        G = [_graph(w, self.window) for w in wins]
        t = lambda k, dt: torch.as_tensor(np.stack([g[k] for g in G]) if k < 4 else np.array([g[k] for g in G]), device=self.device, dtype=dt)
        return t(0, torch.long), t(1, torch.long), t(2, torch.float32), t(3, torch.float32), t(4, torch.long), t(5, torch.long)

    def fit(self, df):
        torch.manual_seed(self.seed); np.random.seed(self.seed); dev = self.device
        d = df.sort_values(["userId", "time_idx"])
        self.hist = {u: (g.movieId.to_numpy() + 1, g.rating.to_numpy()) for u, g in d.groupby("userId")}
        wins, ys = [], []
        for u, (it, rt) in self.hist.items():
            for t in range(1, len(it)):
                tg = [x for x, r in zip(it[t:t + self.horizon], rt[t:t + self.horizon]) if r >= self.like_thr]
                if not tg: continue
                wins.append(it[max(0, t - self.window):t]); y = np.zeros(self.horizon, np.int64); y[:len(tg)] = tg; ys.append(y)
        data = self._batch(wins); Y = torch.as_tensor(np.stack(ys), device=dev)
        self.net = _Net(self.n_items, self.dim, self.steps, self.dropout).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        self.net.train()
        for _ in range(self.epochs):
            for b in torch.randperm(len(Y), device=dev).split(self.batch):
                s = self.net(*[x[b] for x in data])
                lp = F.log_softmax(self.net.logits(s), -1); y = Y[b]; m = y > 0
                loss = -(lp.gather(1, (y - 1).clamp(min=0)) * m).sum() / m.sum()
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def score(self, users):
        self.net.eval()
        wins = [self.hist[u][0][-self.window:] if u in self.hist else np.array([1]) for u in users]
        data = self._batch(wins)
        return torch.cat([self.net.logits(self.net(*[x[s:s + 256] for x in data])) for s in range(0, len(wins), 256)]).cpu().numpy()
