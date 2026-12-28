"""Receive (space) diversity: one transmission, N receive antennas, one neural receiver per antenna.

Section 4.5 of the report lets three DNNs vote on the same received signal. They all see the same
fade and the same noise, so that is model averaging, not diversity. Here every DNN listens to its
own antenna. The antennas fade independently, so it is unlikely that all copies are bad at once.
The networks are the ones trained for a single antenna; nothing is retrained.
"""
from dataclasses import replace
import torch
from .classical import estimate, mmse_detect
from .experiments import LINKS
from .phy import simulate

ANTENNAS = (1, 2, 3, 4)


def antennas(sim, n):
    """The same transmission as received by the first n antennas only."""
    return {**sim, "y": sim["y"][:, :, :n], "Y": sim["Y"][:, :, :n], "H": sim["H"][:, :n]}


def per_antenna(net, sim):
    """[N,B,S,T,K,mu] logits of a single-antenna receiver applied to every antenna separately."""
    B, S, N, K = sim["y"].shape
    one = lambda v: v.transpose(1, 2).reshape(B * N, S, 1, K)
    z = net({"y": one(sim["y"]), "Y": one(sim["Y"]), "n0": sim["n0"].repeat_interleave(N),
             "H": sim["H"].reshape(B * N, 1, *sim["H"].shape[2:])})
    return z.unflatten(0, (B, N)).transpose(0, 1)


def soft_combine(z):
    """Add the log-likelihood ratios: optimal when the antennas have independent fading and noise."""
    return z.sum(0)


def vote(z):
    """Majority of the hard decisions (use an odd number of antennas)."""
    return torch.sign(z).sum(0)


@torch.no_grad()
def receivers(nets, frames, snr, base="p64"):
    """Simulate one batch. Returns (sim, {(receiver, N): logits}). nets needs 'dnn'; optional are
    'cnn' and 'dnn-seed1', 'dnn-seed2' for the report's vote on one signal."""
    link = replace(LINKS[base], nr=max(ANTENNAS))
    sim = simulate(link, frames, snr)
    z = {k: per_antenna(nets[k], sim) for k in ("dnn", "cnn") if k in nets}
    out = {}
    for n in ANTENNAS:
        s, l = antennas(sim, n), replace(link, nr=n)
        out["lmmse", n] = mmse_detect(l, s["Y"], estimate(l, s, "lmmse"), s["n0"])[0]   # with nt=1 this is MRC
        for k in z:
            out[k, n] = soft_combine(z[k][:n])
        if n % 2 and n > 1:
            out["dnn-vote", n] = vote(z["dnn"][:n])
    if "dnn-seed2" in nets:
        s = antennas(sim, 1)
        out["dnn-same-signal", 1] = vote(torch.stack([nets[k](s) for k in ("dnn", "dnn-seed1", "dnn-seed2")]))
    return sim, out
