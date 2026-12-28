"""Transmitter, multipath channel and front end for SISO and MIMO OFDM.

Tensor layout: B = frame, S = OFDM symbol in the frame, T/R = Tx/Rx antenna, K = subcarrier.
The first OFDM symbol of each frame carries the pilots. Subcarriers of that symbol that are not
pilots carry data. With several Tx antennas the pilot comb is shared: antenna t sends pilots on
every Nt-th pilot subcarrier and the other antennas stay silent there.
"""
from dataclasses import dataclass, asdict
from functools import cached_property
import math
import torch

# Appendix A of the report: ETU power profile on sample-spaced delays
ETU_DB = (-1, -1, -1, 0, 0, 0, -3, -5, -7)
ETU_DELAY = (0, 2, 3, 5, 6, 8, 11, 13, 15)


@dataclass(frozen=True)
class Link:
    nt: int = 1
    nr: int = 1
    mu: int = 2              # bits per symbol: 2 = QPSK, 4 = 16QAM, 6 = 64QAM
    pilots: int = 64         # pilot subcarriers in the first symbol, over all Tx antennas
    cp: int = 16             # cyclic prefix length, 0 = no CP
    clip_db: float | None = None   # clipping ratio A/sigma in dB
    K: int = 64
    S: int = 2               # OFDM symbols per frame, including the pilot symbol

    def __post_init__(self):
        assert self.mu in (2, 4, 6) and self.K % self.pilots == 0
        assert self.pilots % self.nt == 0, "pilots must divide evenly between Tx antennas"

    def to_dict(self):
        return asdict(self)

    @cached_property
    def pilot_idx(self):
        """[T, pilots/nt] pilot subcarriers of each Tx antenna."""
        comb = torch.arange(0, self.K, self.K // self.pilots)
        return torch.stack([comb[t::self.nt] for t in range(self.nt)])

    @cached_property
    def data_mask(self):
        """[S, K] True where a subcarrier carries data."""
        m = torch.ones(self.S, self.K, dtype=torch.bool)
        m[0, self.pilot_idx.flatten()] = False
        return m

    @cached_property
    def pilot_symbols(self):
        """[K] fixed unit-power QPSK pilot sequence."""
        g = torch.Generator("cpu").manual_seed(2018)
        b = torch.randint(0, 2, (2, self.K), generator=g, device="cpu").to(torch.get_default_device()) * 2.0 - 1
        return torch.complex(b[0], b[1]) / math.sqrt(2)

    @property
    def nominal_se(self):
        """Error-free spectral efficiency in bit/s/Hz after pilot and CP overhead."""
        frac = self.data_mask.float().mean().item()
        return self.nt * self.mu * frac * self.K / (self.K + self.cp)


# ---------------------------------------------------------------- modulation
def pam(mu):
    """Gray-mapped PAM levels, indexed by the integer value of mu/2 bits (MSB first)."""
    m = 2 ** (mu // 2)
    lev = torch.empty(m)
    for i in range(m):
        lev[i ^ (i >> 1)] = 2 * i - (m - 1)
    return lev / math.sqrt(2 * (m * m - 1) / 3)


def pam_bits(mu):
    n = mu // 2
    i = torch.arange(2 ** n)
    return torch.stack([(i >> (n - 1 - b)) & 1 for b in range(n)], -1).float()


def modulate(bits, mu):
    """bits [..., mu] in {0,1} -> unit-power square QAM."""
    n = mu // 2
    w = 2 ** torch.arange(n - 1, -1, -1)
    lev = pam(mu)
    b = bits.long()
    return torch.complex(lev[(b[..., :n] * w).sum(-1)], lev[(b[..., n:] * w).sum(-1)])


def constellation(mu):
    """(points [M], bits [M, mu])"""
    i = torch.arange(2 ** mu)
    b = torch.stack([(i >> (mu - 1 - k)) & 1 for k in range(mu)], -1).float()
    return modulate(b, mu), b


# ---------------------------------------------------------------- channel
def pdp():
    p = 10 ** (torch.tensor(ETU_DB, dtype=torch.float32) / 10)
    return p / p.sum()


def dft_taps(K, delays):
    """[K, L] matrix from tap gains to the frequency response."""
    k = torch.arange(K, dtype=torch.float32)[:, None]
    d = torch.as_tensor(delays, dtype=torch.float32)[None]
    ph = -2 * math.pi * k * d / K
    return torch.complex(torch.cos(ph), torch.sin(ph))


def crandn(*shape):
    return torch.complex(torch.randn(*shape), torch.randn(*shape)) / math.sqrt(2)


def simulate(link: Link, B, snr_db):
    """Send B frames. snr_db is a scalar or a [B] tensor: mean received power per Rx antenna / N0.

    Returns bits [B,S,T,K,mu], y (time domain, CP removed) [B,S,R,K], Y (its DFT) [B,S,R,K],
    H [B,R,T,K] and n0 [B].
    """
    K, S, nt, nr = link.K, link.S, link.nt, link.nr
    # one extra random symbol goes first, so the pilot symbol also sees inter-block interference
    bits = torch.randint(0, 2, (B, S + 1, nt, K, link.mu)).float()
    X = modulate(bits, link.mu) / math.sqrt(nt)
    pidx = link.pilot_idx
    X[:, 1, :, pidx.flatten()] = 0
    for t in range(nt):
        X[:, 1, t, pidx[t]] = link.pilot_symbols[pidx[t]]
    x = torch.fft.ifft(X, dim=-1, norm="ortho")
    if link.clip_db is not None:
        A = 10 ** (link.clip_db / 20) / math.sqrt(nt)
        x = x * (A / x.abs().clamp_min(1e-12)).clamp_max(1.0)
    if link.cp:
        x = torch.cat([x[..., -link.cp:], x], -1)
    stream = x.transpose(1, 2).reshape(B, nt, -1)

    h = crandn(B, nr, nt, len(ETU_DELAY)) * pdp().sqrt()
    N = stream.shape[-1]
    y = torch.zeros(B, nr, N, dtype=torch.complex64)
    for l, d in enumerate(ETU_DELAY):
        y[..., d:] += h[..., l] @ stream[..., :N - d]
    n0 = 10 ** (-torch.as_tensor(snr_db, dtype=torch.float32) / 10)
    n0 = n0.expand(B).clone()
    y = y + crandn(B, nr, N) * n0.sqrt()[:, None, None]
    y = y.reshape(B, nr, S + 1, K + link.cp)[:, :, 1:, link.cp:].transpose(1, 2)
    H = torch.einsum("brtl,kl->brtk", h, dft_taps(K, ETU_DELAY))
    return dict(bits=bits[:, 1:], y=y, Y=torch.fft.fft(y, dim=-1, norm="ortho"), H=H, n0=n0)
