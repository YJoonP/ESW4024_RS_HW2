"""Forward skip-gram (item2vec-style) next-window model: item i at position t predicts items at t+1..t+W
(full softmax over items, optional liked-only targets). User score = recency-weighted sum of log-probs from the last m items."""
import numpy as np, torch, torch.nn.functional as F

class Item2Vec:
    def __init__(self, n_users, n_items, dim=128, window=5, epochs=40, lr=3e-3, batch=4096, wd=0.0, last_m=10, decay=0.8,
                 target_min_rating=4.0, both_dirs=False, seed=0, device="cuda"):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def fit(self, df):
        torch.manual_seed(self.seed); np.random.seed(self.seed); dev = self.device
        d = df.sort_values(["userId", "time_idx"])
        self.hist = {u: g.to_numpy() for u, g in d.groupby("userId").movieId}
        rats = {u: g.to_numpy() for u, g in d.groupby("userId").rating}
        I, J, Wt = [], [], []
        for u, s in self.hist.items():
            ok = rats[u] >= (self.target_min_rating or -1)
            for k in range(1, self.window + 1):
                if len(s) <= k: break
                a, b, m = s[:-k], s[k:], ok[k:]
                I.append(a[m]); J.append(b[m]); Wt.append(np.full(m.sum(), 1.0 / k))
                if self.both_dirs:
                    m2 = ok[:-k]; I.append(b[m2]); J.append(a[m2]); Wt.append(np.full(m2.sum(), 0.5 / k))
        I = torch.tensor(np.concatenate(I), device=dev); J = torch.tensor(np.concatenate(J), device=dev)
        Wt = torch.tensor(np.concatenate(Wt), device=dev, dtype=torch.float32)
        self.Ein = torch.nn.Embedding(self.n_items, self.dim).to(dev); self.Eout = torch.nn.Embedding(self.n_items, self.dim).to(dev)
        self.bias = torch.nn.Parameter(torch.zeros(self.n_items, device=dev))
        torch.nn.init.normal_(self.Ein.weight, std=0.05); torch.nn.init.normal_(self.Eout.weight, std=0.05)
        opt = torch.optim.AdamW(list(self.Ein.parameters()) + list(self.Eout.parameters()) + [self.bias], lr=self.lr, weight_decay=self.wd)
        for _ in range(self.epochs):
            for b in torch.randperm(len(I), device=dev).split(self.batch):
                lg = self.Ein(I[b]) @ self.Eout.weight.T + self.bias
                loss = (F.cross_entropy(lg, J[b], reduction="none") * Wt[b]).sum() / Wt[b].sum()
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def score(self, users):
        dev = self.device; out = []
        LP = torch.log_softmax(self.Ein.weight @ self.Eout.weight.T + self.bias, 1)  # items x items
        for u in users:
            s = self.hist.get(u, np.zeros(0, dtype=np.int64))[-self.last_m:]
            if len(s) == 0: out.append(np.zeros(self.n_items, dtype=np.float32)); continue
            w = torch.tensor(self.decay ** np.arange(len(s))[::-1].copy(), device=dev, dtype=torch.float32)
            out.append(((LP[torch.tensor(s, device=dev)] * w[:, None]).sum(0) / w.sum()).cpu().numpy())
        return np.stack(out)
