"""Neural receivers. Both return bit logits (positive means bit 1) of shape [B,S,T,K,mu]."""
import math
import torch
from torch import nn
from .classical import estimate, ls_at_pilots, mmse_detect
from .phy import Link


class DNN(nn.Module):
    """The report's fully connected receiver: raw time-domain frame in, 16 bits out.

    As in the paper, one network predicts one group of subcarriers in the data symbol. The default
    group is subcarriers 8-15 (bits 16-31 for QPSK). A whole-band receiver needs K/8 copies.
    """
    band = slice(8, 16)

    def __init__(self, link: Link, hidden=(500, 250, 120)):
        super().__init__()
        self.link = link
        dims = [2 * link.S * link.nr * link.K, *hidden]
        layers = []
        for a, b in zip(dims, dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.Linear(dims[-1], link.nt * 8 * link.mu))

    def forward(self, sim):
        y = sim["y"]
        z = self.net(torch.view_as_real(y).flatten(1))
        out = torch.zeros(len(y), self.link.S, self.link.nt, self.link.K, self.link.mu)
        out[:, -1, :, self.band] = z.view(len(y), self.link.nt, 8, self.link.mu)
        return out

    def loss(self, sim):
        """MSE between sigmoid outputs and bits, as in the report."""
        p = torch.sigmoid(self(sim)[:, -1, :, self.band])
        return ((p - sim["bits"][:, -1, :, self.band]) ** 2).mean()


class CircularConv(nn.Conv1d):
    """Conv1d with circular padding. The DFT grid wraps around, so there is no band edge.
    Same result as padding_mode="circular" but about twice as fast on the GPU."""

    def forward(self, x):
        p = self.dilation[0] * (self.kernel_size[0] // 2)
        return super().forward(torch.cat([x[..., -p:], x, x[..., :p]], -1))


class ResBlock(nn.Module):
    def __init__(self, ch, k, dil):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(8, ch), nn.ReLU(), CircularConv(ch, ch, k, dilation=dil),
                               nn.GroupNorm(8, ch), nn.ReLU(), CircularConv(ch, ch, k))

    def forward(self, x):
        return x + self.f(x)


class CNN(nn.Module):
    """Residual 1-D CNN over the subcarriers, for any antenna count and QAM order.

    Inputs are the received grid, the pilot observations and a simple LS-DFT channel estimate with
    its linear MMSE detection. The network learns a correction to that detector's LLRs. It never
    sees the true channel or its statistics.
    """

    def __init__(self, link: Link, ch=64, dilations=(1, 2, 4, 8), k=5):
        super().__init__()
        self.link = link
        T, R, S = link.nt, link.nr, link.S
        n_in = S * (2 * R + 4 * T + T * link.mu) + 4 * R * T + T * T + T + 1
        self.inp = CircularConv(n_in, ch, k)
        self.blocks = nn.Sequential(*[ResBlock(ch, k, d) for d in dilations])
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.ReLU(), nn.Conv1d(ch, S * T * link.mu, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.scale = nn.Parameter(torch.tensor(0.5))
        mask = torch.zeros(T, link.K)
        for t in range(T):
            mask[t, link.pilot_idx[t]] = 1
        self.register_buffer("mask", mask, persistent=False)

    def features(self, sim):
        link, Y, n0 = self.link, sim["Y"], sim["n0"]
        B, K = len(Y), link.K
        ri = lambda z: torch.view_as_real(z).movedim(-1, 1).reshape(B, -1, K)
        Hh = estimate(link, sim, "ls-dft")
        llr, x, _ = mmse_detect(link, Y, Hh, n0)
        llr = llr.clamp(-20, 20)
        hp = torch.zeros_like(Hh)
        obs = ls_at_pilots(link, Y)
        for t in range(link.nt):
            hp[:, :, t, link.pilot_idx[t]] = obs[:, :, t]
        mf = torch.einsum("brtk,bsrk->bstk", Hh.conj(), Y) / math.sqrt(link.nr)
        G = torch.einsum("brtk,bruk->btuk", Hh.conj(), Hh) / link.nr
        iu = torch.triu_indices(link.nt, link.nt, 1)
        gram = torch.cat([torch.diagonal(G, dim1=1, dim2=2).real.transpose(1, 2), ri(G[:, iu[0], iu[1]])], 1)
        base = llr.permute(0, 1, 2, 4, 3).reshape(B, -1, K)
        snr = (-torch.log10(n0) / 3)[:, None, None].expand(B, 1, K)
        x = x / x.abs().clamp_min(2) * 2
        f = torch.cat([ri(Y), ri(mf), ri(x), base / 10, ri(Hh), ri(hp), gram, self.mask.expand(B, -1, -1), snr], 1)
        return f, base

    def forward(self, sim):
        with torch.no_grad():
            f, base = self.features(sim)
        z = self.out(self.blocks(self.inp(f))) + self.scale * base
        L = self.link
        return z.view(len(z), L.S, L.nt, L.mu, L.K).transpose(-1, -2)

    def loss(self, sim):
        """Binary cross-entropy over all data subcarriers; minimising it maximises achievable rate."""
        m = self.link.data_mask
        z, b = self(sim).transpose(2, 3)[:, m], sim["bits"].transpose(2, 3)[:, m]
        return nn.functional.binary_cross_entropy_with_logits(z, b)


def build(kind, link, **kw):
    from .sota import EqDeepRx, Transformer
    return {"dnn": DNN, "cnn": CNN, "eqdeeprx": EqDeepRx, "transformer": Transformer}[kind](link, **kw)
