"""Recent receivers from papers that cite Ye et al., rebuilt from their descriptions.

No official code was found for either, so these are re-implementations for this project's link.
Every deviation from the papers is listed in the class docstrings. Both return bit logits
[B,S,T,K,mu] like the receivers in models.py and train on the same data.
"""
import math
import torch
from torch import nn
from .classical import _dft_ls_matrix, ls_at_pilots, mmse_detect
from .phy import Link, modulate


def bce(z, sim, link, weight=None):
    m = link.data_mask
    l = nn.functional.binary_cross_entropy_with_logits(
        z.transpose(2, 3)[:, m], sim["bits"].transpose(2, 3)[:, m], reduction="none").mean((1, 2, 3))
    return (l if weight is None else l * weight).mean()


def mixed(net, x):
    """bfloat16 while training on a GPU (faster), full precision everywhere else."""
    return torch.autocast(x.device.type, torch.bfloat16, enabled=net.training and x.is_cuda)


class SepConv(nn.Sequential):
    """Depthwise-separable 2-D convolution over (OFDM symbol, subcarrier), zero padded."""

    def __init__(self, a, b, kernel):
        super().__init__(nn.Conv2d(a, a, kernel, padding=(kernel[0] // 2, kernel[1] // 2), groups=a), nn.Conv2d(a, b, 1))


class SubsampledBlock(nn.Module):
    """A + U f D A: full-resolution skip, residual branch on every n-th subcarrier (Fig. 4)."""

    def __init__(self, a, b, n, k1, k2):
        super().__init__()
        self.n = n
        norm = lambda c: nn.GroupNorm(8, c) if c % 8 == 0 else nn.Identity()
        self.f = nn.Sequential(norm(a), nn.ReLU(), SepConv(a, b, k1), norm(b), nn.ReLU(), SepConv(b, b, k2))
        self.skip = nn.Identity() if a == b else nn.Conv2d(a, b, 1)

    def forward(self, x):
        r = self.f(x[..., ::self.n])
        if self.n > 1:
            r = r.repeat_interleave(self.n, -1)[..., :x.shape[-1]]
        return self.skip(x) + r


class EqDeepRx(nn.Module):
    """EqDeepRx (Honkala, Korpi, Raninen, Huttunen, arXiv:2602.11834, 2026).

    DenoiseNN cleans the LS estimate at the pilots, separately per antenna pair; LMMSE and
    regularised zero-forcing equalise in parallel; DetectorNN and DemapperNN then treat every MIMO
    layer separately with shared weights. Widths, depths and subsampling follow Table I.

    Changes for this link: the pilots are interpolated with the LS-DFT fit instead of linearly,
    because 16 pilots are too few for linear interpolation on this channel; the time kernel is 3
    instead of 13 (two symbols per frame); the equaliser's noise variance is an extra input, since
    with one antenna both equalisers are identical and carry no reliability; the noise power is
    known; GroupNorm replaces the paper's variance regulariser and Adam replaces LAMB.
    """

    def __init__(self, link: Link, ch=64):
        super().__init__()
        self.link = link
        F, T1 = (1, 13), (3, 1)
        w = [2, ch, ch, ch, 2]
        self.denoise = nn.Sequential(*[SubsampledBlock(a, b, n, F, F) for a, b, n in zip(w, w[1:], (1, 4, 2, 1))])
        self.inp = nn.Conv2d(7, ch, 1)
        self.sections = nn.ModuleList(
            nn.Sequential(SubsampledBlock(ch, ch, 1, F, T1), SubsampledBlock(ch, ch, 8, F, T1)) for _ in range(4))
        d = [ch, 32, 32, 32, link.mu]
        self.demap = nn.ModuleList(
            nn.ModuleList([nn.Sequential(nn.ReLU(), nn.Conv2d(a, b, 1), nn.ReLU(), nn.Conv2d(b, b, 1)),
                           nn.Conv2d(a, b, 1) if a != b else nn.Identity()]) for a, b in zip(d, d[1:]))
        f, s = torch.linspace(-1, 1, link.K), torch.linspace(-1, 1, link.S)
        self.register_buffer("pos", torch.stack([f.expand(link.S, -1), s[:, None].expand(-1, link.K)]), persistent=False)

    def run(self, sim):
        L, Y, n0 = self.link, sim["Y"], sim["n0"]
        B = len(Y)
        hp = ls_at_pilots(L, Y)
        z = self.denoise(torch.view_as_real(hp.reshape(B * L.nr * L.nt, 1, -1)).permute(0, 3, 1, 2))
        hp = torch.complex(z[:, 0], z[:, 1]).reshape(hp.shape)
        H = torch.einsum("tkp,brtp->brtk", _dft_ls_matrix(L), hp)
        ri = lambda v: torch.view_as_real(v / v.abs().clamp_min(3) * 3)
        _, x1, var = mmse_detect(L, Y, H, n0)
        _, x2, _ = mmse_detect(L, Y, H, torch.full_like(n0, 1e-4))
        f = torch.cat([ri(x1), ri(x2), var.clamp(1e-5, 1e5).log10()[..., None] / 5], -1)     # B,S,T,K,5
        f = f.transpose(1, 2).reshape(B * L.nt, L.S, L.K, 5).permute(0, 3, 1, 2)
        symbols = []
        with mixed(self, f):
            a = self.inp(torch.cat([f, self.pos.expand(len(f), -1, -1, -1)], 1))
            for s in self.sections:
                a = a + s(a)
                symbols.append(a[:, :2])
            for block, skip in self.demap:
                a = skip(a) + block(a)
        a = a.float()
        return a.reshape(B, L.nt, L.mu, L.S, L.K).permute(0, 3, 1, 4, 2), symbols

    def forward(self, sim):
        return self.run(sim)[0]

    def loss(self, sim):
        """Eq. 13: SNR-weighted cross-entropy plus a small symbol loss after every section."""
        z, symbols = self.run(sim)
        L = self.link
        x = torch.view_as_real(modulate(sim["bits"], L.mu)).transpose(1, 2).reshape(-1, L.S, L.K, 2).permute(0, 3, 1, 2)
        w = torch.log2(1 + 1 / sim["n0"])
        w = w / w.mean()
        sym = sum(((s - x) ** 2)[:, :, L.data_mask].mean() for s in symbols)
        return bce(z, sim, L, w) + 1e-4 * sym


class Transformer(nn.Module):
    """Unified transformer receiver (Kawai, Koodli, arXiv:2508.17960, 2025).

    Every resource element is one token holding the raw received samples; four encoder layers with
    four heads; no normalisation before the first attention, so amplitudes survive; layer norm, MLP
    and dense projection at the output. No channel estimate and no equaliser is supplied.

    Changes for this link: attention spans the whole 2 x 64 grid instead of 14 x 12 tiles; pilot
    symbols and noise power are extra inputs. The paper does not state the width; 128 is used here.
    """

    def __init__(self, link: Link, d=128, layers=4, heads=4):
        super().__init__()
        self.link, self.heads = link, heads
        self.inp = nn.Linear(2 * link.nr + 2 * link.nt + 1, d)
        self.pos = nn.Parameter(torch.randn(link.S * link.K, d) * 0.02)
        mlp = lambda: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.norm = nn.ModuleList(nn.Identity() if i == 0 else nn.LayerNorm(d) for i in range(layers))
        self.qkv = nn.ModuleList(nn.Linear(d, 3 * d) for _ in range(layers))
        self.proj = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.mlp = nn.ModuleList(mlp() for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, link.nt * link.mu))

    def forward(self, sim):
        L, Y = self.link, sim["Y"]
        B = len(Y)
        pil = torch.zeros(L.S, L.K, L.nt, 2)
        for t in range(L.nt):
            pil[0, L.pilot_idx[t], t] = torch.view_as_real(L.pilot_symbols[L.pilot_idx[t]])
        y = torch.view_as_real(Y.transpose(2, 3)).flatten(3)                          # B,S,K,2R
        snr = (-torch.log10(sim["n0"]) / 3)[:, None, None, None].expand(B, L.S, L.K, 1)
        with mixed(self, y):
            x = self.inp(torch.cat([y, pil.flatten(2).expand(B, -1, -1, -1), snr], -1)).flatten(1, 2) + self.pos
            for norm, qkv, proj, mlp in zip(self.norm, self.qkv, self.proj, self.mlp):
                q, k, v = qkv(norm(x)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
                a = nn.functional.scaled_dot_product_attention(q, k, v)
                x = x + proj(a.transpose(1, 2).flatten(2))
                x = x + mlp(x)
            x = self.head(x)
        return x.float().reshape(B, L.S, L.K, L.nt, L.mu).transpose(2, 3)

    def loss(self, sim):
        return bce(self(sim), sim, self.link)
