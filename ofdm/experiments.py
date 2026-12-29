"""Every trained configuration. `python run.py list` prints this table."""
from .phy import Link

SISO = dict(p64=Link(), p16=Link(pilots=16), p8=Link(pilots=8), nocp=Link(cp=0), clip=Link(clip_db=1.0))
MIMO = {
    "mimo2_qpsk": Link(2, 2, 2, pilots=32),
    "mimo2_16qam": Link(2, 2, 4, pilots=32),
    "mimo2_16qam_nocp": Link(2, 2, 4, pilots=32, cp=0),
    "mimo4_16qam": Link(4, 4, 4, pilots=64),
}
LINKS = {**SISO, **MIMO}

# run name -> (link, model, seed)
RUNS = {f"{k}_{m}": (k, m, 0) for k in SISO for m in ("dnn", "cnn")}
RUNS |= {"p64_dnn_s1": ("p64", "dnn", 1), "p64_dnn_s2": ("p64", "dnn", 2), "mimo2_qpsk_dnn": ("mimo2_qpsk", "dnn", 0)}
RUNS |= {f"{k}_cnn": (k, "cnn", 0) for k in MIMO}
# recent receivers from the literature, see sota.py
RUNS |= {f"{k}_{m}": (k, m, 0) for m in ("eqdeeprx", "transformer") for k in LINKS}
