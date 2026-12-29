import math, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import pytest, torch
import ofdm.train  # selects the GPU when there is one
from ofdm.phy import *
from ofdm.classical import *
from ofdm.models import build


@pytest.mark.parametrize("mu", [2, 4, 6])
def test_qam_unit_power_and_gray(mu):
    p, b = constellation(mu)
    assert abs((p.abs() ** 2).mean() - 1) < 1e-5
    d = (p[:, None] - p[None]).abs()
    near = (d > 0) & (d < d[d > 1e-6].min() * 1.01)
    assert ((b[:, None] != b[None]).sum(-1)[near] == 1).all()


@pytest.mark.parametrize("nt,mu,p", [(1, 2, 64), (1, 4, 16), (2, 4, 32), (4, 2, 64)])
def test_noiseless_link_is_error_free(nt, mu, p):
    link = Link(nt=nt, nr=nt, mu=mu, pilots=p)
    s = simulate(link, 200, 90.0)
    H = estimate(link, s, "ls-dft")
    assert (H - s["H"]).abs().max() < 1e-2      # 16 pilots per antenna identify 16 taps
    llr, _, _ = mmse_detect(link, s["Y"], H, s["n0"])
    m = link.data_mask
    err = ((llr > 0) != (s["bits"] > 0.5)).transpose(2, 3)[:, m].float().mean()
    assert err < 1e-4


def test_siso_ber_matches_rayleigh_theory():
    link, snr = Link(), 10.0
    s = simulate(link, 20000, snr)
    llr, _, _ = mmse_detect(link, s["Y"], s["H"], s["n0"])
    ber = ((llr > 0) != (s["bits"] > 0.5))[:, 1].float().mean().item()
    g = 10 ** (snr / 10) / 2
    assert abs(ber / (0.5 * (1 - math.sqrt(g / (1 + g)))) - 1) < 0.03


def test_no_cp_adds_interference_and_power_is_normalised():
    a, b = simulate(Link(), 5000, 60.0), simulate(Link(cp=0), 5000, 60.0)
    X = lambda s: modulate(s["bits"], 2)[:, 1, 0]
    res = lambda s: ((s["Y"][:, 1, 0] - s["H"][:, 0, 0] * X(s)).abs() ** 2).mean().item()
    assert res(a) < 1e-5 and res(b) > 1e-2
    for nt in (1, 2, 4):
        s = simulate(Link(nt=nt, nr=nt), 5000, 60.0)
        assert abs((s["Y"].abs() ** 2).mean().item() - 1) < 0.05


def test_ml_beats_linear_and_matches_it_for_siso():
    link = Link(nt=2, nr=2, pilots=32)
    s = simulate(link, 2000, 12.0)
    e = lambda l: ((l > 0) != (s["bits"] > .5))[:, 1].float().mean().item()
    assert e(ml_detect(link, s["Y"], s["H"], s["n0"])) < 0.7 * e(mmse_detect(link, s["Y"], s["H"], s["n0"])[0])
    l1 = Link(); s = simulate(l1, 500, 12.0)
    assert ((ml_detect(l1, s["Y"], s["H"], s["n0"]) > 0) == (mmse_detect(l1, s["Y"], s["H"], s["n0"])[0] > 0)).float().mean() > 0.9999


def test_lmmse_is_best_estimator():
    link = Link(pilots=16)
    s = simulate(link, 3000, 15.0)
    mse = {m: ((estimate(link, s, m) - s["H"]).abs() ** 2).mean().item()
           for m in ("lmmse", "ls-linear", "ls-spline", "ls-dft")}
    assert min(mse, key=mse.get) == "lmmse", mse


@pytest.mark.parametrize("nt", [1, 2])
def test_untrained_cnn_equals_its_baseline(nt):
    link = Link(nt=nt, nr=nt, mu=4, pilots=32)
    s = simulate(link, 50, 20.0)
    base = mmse_detect(link, s["Y"], estimate(link, s, "ls-dft"), s["n0"])[0]
    assert ((build("cnn", link)(s) > 0) == (base > 0)).float().mean() > 0.999



def test_circular_conv_equals_torch():
    from ofdm.models import CircularConv
    a = CircularConv(4, 6, 5, dilation=4)
    b = torch.nn.Conv1d(4, 6, 5, dilation=4, padding=8, padding_mode="circular")
    b.load_state_dict(a.state_dict())
    x = torch.randn(3, 4, 64)
    assert torch.allclose(a(x), b(x), atol=1e-5)


def test_receive_diversity():
    """Per-antenna detection plus LLR addition equals MRC, and errors fall much faster than voting on one signal."""
    from ofdm.diversity import antennas, per_antenna, soft_combine
    link = Link(nr=3)
    s = simulate(link, 3000, 10.0)
    single = lambda q: mmse_detect(Link(), q["Y"], q["H"], q["n0"])[0]
    mrc = mmse_detect(link, s["Y"], s["H"], s["n0"])[0]
    comb = soft_combine(per_antenna(single, s))
    assert ((mrc > 0) == (comb > 0)).float().mean() > 0.9999
    e = lambda l: ((l > 0) != (s["bits"] > .5))[:, 1].float().mean().item()
    assert e(comb) < 0.1 * e(single(antennas(s, 1)))


@pytest.mark.parametrize("kind", ["eqdeeprx", "transformer"])
@pytest.mark.parametrize("name", ["p8", "nocp", "mimo2_16qam", "mimo4_16qam"])
def test_recent_receivers_shapes_and_gradients(kind, name):
    from ofdm.experiments import LINKS
    link = LINKS[name]
    net, s = build(kind, link), simulate(link, 4, 20.0)
    assert net(s).shape == s["bits"].shape
    loss = net.loss(s)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_eqdeeprx_size_matches_paper():
    """Table III lists 116k parameters; the output layer here is smaller (fewer bits per symbol)."""
    assert abs(sum(p.numel() for p in build("eqdeeprx", Link()).parameters()) - 116e3) < 3e3
