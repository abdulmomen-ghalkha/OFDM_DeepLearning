"""Channel estimators (LS, MMSE) and MIMO detectors (linear MMSE, maximum likelihood)."""
from functools import lru_cache
import math
import torch
from scipy.interpolate import CubicSpline
from .phy import Link, constellation, dft_taps, pam, pam_bits, pdp, ETU_DELAY


def ls_at_pilots(link: Link, Y):
    """[B,R,T,P] least-squares estimates on each antenna's own pilots."""
    return torch.stack([Y[:, 0][..., p] * link.pilot_symbols[p].conj() for p in link.pilot_idx], 2)


def _interp(link, hp, kind):
    """Interpolate over the subcarriers, extrapolating at the band edge like the report's LS_CE."""
    out = torch.empty(*hp.shape[:3], link.K, dtype=torch.complex64)
    k = torch.arange(link.K, dtype=torch.float32)
    for t in range(link.nt):
        p = link.pilot_idx[t].float()
        v = hp[:, :, t]
        if kind == "spline":
            out[:, :, t] = torch.from_numpy(
                CubicSpline(p.cpu().numpy(), v.cpu().numpy(), axis=-1)(k.cpu().numpy())).to(out)
        else:
            i = (torch.searchsorted(p, k, right=True) - 1).clamp(0, len(p) - 2)
            w = (k - p[i]) / (p[i + 1] - p[i])
            out[:, :, t] = v[..., i] * (1 - w) + v[..., i + 1] * w
    return out


@lru_cache(None)
def _dft_ls_matrix(link):
    """Least-squares fit of a channel no longer than 16 samples; uses no channel statistics."""
    F = dft_taps(link.K, range(min(16, link.pilots // link.nt)))
    return torch.stack([F @ torch.linalg.pinv(F[p]) for p in link.pilot_idx])


@lru_cache(None)
def _lmmse_matrix(link, n0):
    F = dft_taps(link.K, ETU_DELAY).to(torch.complex128)
    R = (F * pdp().double()) @ F.conj().T
    out = []
    for p in link.pilot_idx:
        Rpp = R[p][:, p] + n0 * torch.eye(len(p), dtype=torch.complex128)
        out.append(R[:, p] @ torch.linalg.inv(Rpp))
    return torch.stack(out).to(torch.complex64)


def estimate(link: Link, sim, method):
    """[B,R,T,K] channel estimate. 'lmmse' needs the same SNR for every frame."""
    if method == "perfect":
        return sim["H"]
    if method == "none":
        return torch.ones_like(sim["H"])
    hp = ls_at_pilots(link, sim["Y"])
    if method in ("ls-linear", "ls-spline"):
        return _interp(link, hp, method[3:])
    if method == "ls-dft":
        return torch.einsum("tkp,brtp->brtk", _dft_ls_matrix(link), hp)
    n0 = sim["n0"][0].item()
    if method == "lmmse":
        return torch.einsum("tkp,brtp->brtk", _lmmse_matrix(link, n0), hp)
    raise ValueError(method)


def _pam_llr(z, var, mu):
    """Max-log LLRs (positive means bit 1) for one real dimension; var is the complex noise variance."""
    d = -(z[..., None] - pam(mu)) ** 2 / var[..., None]
    b = pam_bits(mu).bool()
    return torch.stack([d[..., b[:, i]].amax(-1) - d[..., ~b[:, i]].amax(-1) for i in range(mu // 2)], -1)


def mmse_detect(link: Link, Y, Hhat, n0):
    """Unbiased linear MMSE detection. Returns LLRs [B,S,T,K,mu], symbols [B,S,T,K] and their
    noise variance."""
    H = Hhat.permute(0, 3, 1, 2) / math.sqrt(link.nt)               # B,K,R,T
    G = H.mH @ H
    A = torch.linalg.inv(G + n0[:, None, None, None] * torch.eye(link.nt))
    mf = torch.einsum("bkrt,bsrk->bskt", H.conj(), Y)
    x = torch.einsum("bktu,bsku->bskt", A, mf)
    beta = 1 - n0[:, None, None] * torch.diagonal(A, dim1=-2, dim2=-1).real
    beta = beta.clamp(1e-6, 1 - 1e-6)
    x = (x / beta[:, None]).transpose(-1, -2)
    var = ((1 - beta) / beta).transpose(-1, -2)[:, None].expand(x.shape)
    llr = torch.cat([_pam_llr(x.real, var, link.mu), _pam_llr(x.imag, var, link.mu)], -1)
    return llr, x, var


def ml_detect(link: Link, Y, Hhat, n0, chunk=250):
    """Max-log maximum-likelihood detection by full search over all QAM vectors."""
    pts, pb = constellation(link.mu)
    M, nt = len(pts), link.nt
    assert M ** nt <= 4096, "search space too large"
    idx = torch.cartesian_prod(*[torch.arange(M)] * nt).reshape(-1, nt)
    X = pts[idx].T / math.sqrt(nt)                                  # T,C
    bits = pb[idx].reshape(len(idx), -1).bool()                     # C,T*mu
    out = []
    for a in range(0, len(Y), chunk):
        HX = Hhat[a:a + chunk].permute(0, 3, 1, 2) @ X              # B,K,R,C
        y = Y[a:a + chunk].permute(0, 1, 3, 2)                      # B,S,K,R
        m = torch.stack([-((y[:, s, ..., None] - HX).abs() ** 2).sum(-2) for s in range(link.S)], 1)
        m = m / n0[a:a + chunk, None, None, None]
        out.append(torch.stack([m[..., bits[:, i]].amax(-1) - m[..., ~bits[:, i]].amax(-1)
                                for i in range(bits.shape[1])], -1))
    return torch.cat(out).unflatten(-1, (nt, link.mu)).transpose(2, 3)
