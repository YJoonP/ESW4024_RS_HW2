"""Causal long-convolution sequential recommender (FFT conv, past-only), trained with the SASRec loop."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from rs.neural import SASRec


class _CausalConv(nn.Module):
    def __init__(self, L, dim, dropout):
        super().__init__()
        self.L = L
        self.w = nn.Parameter(torch.randn(L, dim) / math.sqrt(dim))
        # per-channel decay lengths spread from ~2 to ~L
        tau = torch.exp(torch.linspace(math.log(2.0), math.log(float(L)), dim))
        self.rho = nn.Parameter(torch.log(torch.expm1(1.0 / tau)))
        self.gate = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, L, D = x.shape
        t = torch.arange(L, device=x.device, dtype=x.dtype)[:, None]
        K = self.w[:L] * torch.exp(-t * F.softplus(self.rho)[None, :])
        n = 2 * L
        y = torch.fft.irfft(torch.fft.rfft(x.float(), n=n, dim=1) * torch.fft.rfft(K.float(), n=n, dim=0)[None], n=n, dim=1)[:, :L]
        y = y.to(x.dtype) * torch.sigmoid(self.gate(x))
        return self.drop(self.out(y))


class _ConvNet(nn.Module):
    def __init__(self, n_items, max_len, dim, n_blocks, n_heads, dropout, use_rating=False, bidir=False):
        super().__init__()
        self.n_items = n_items
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.rat = nn.Embedding(3, dim, padding_idx=0) if use_rating else None
        self.pos = nn.Embedding(max_len, dim)
        self.drop = nn.Dropout(dropout)
        self.ln1 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_blocks)])
        self.conv = nn.ModuleList([_CausalConv(max_len, dim, dropout) for _ in range(n_blocks)])
        self.ln2 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_blocks)])
        self.ffn = nn.ModuleList([nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim), nn.Dropout(dropout)) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, seq, rat=None):
        L = seq.size(1)
        h = self.item(seq) * self.item.embedding_dim ** 0.5 + self.pos(torch.arange(L, device=seq.device))
        if self.rat is not None:
            h = h + self.rat(rat)
        keep = (seq > 0).unsqueeze(-1).to(h.dtype)
        h = self.drop(h) * keep
        for ln1, cv, ln2, ff in zip(self.ln1, self.conv, self.ln2, self.ffn):
            h = h + cv(ln1(h)) * keep
            h = h + ff(ln2(h)) * keep
        return self.norm(h)

    def logits(self, h):
        return h @ self.item.weight[1:self.n_items + 1].T


class ConvRec(SASRec):
    Net = _ConvNet
