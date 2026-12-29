"""Train one receiver on endless simulated frames."""
import json
import math
import os
import pathlib
import time
import torch
from .experiments import LINKS, RUNS
from .models import build
from .phy import simulate

# OFDM_DEVICE=cpu forces the CPU; OFDM_THREADS limits CPU threads per process
torch.set_default_device(os.environ.get("OFDM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
if "OFDM_THREADS" in os.environ:
    torch.set_num_threads(int(os.environ["OFDM_THREADS"]))
ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints"
# DNN: RMSProp + step decay as in the report. SNR in dB is drawn uniformly per frame.
DEFAULTS = {
    "dnn": dict(minutes=15.0, batch=1000, lr=1e-3, snr=(25.0, 25.0)),
    "cnn": dict(minutes=15.0, batch=128, lr=2e-3, snr=(0.0, 30.0)),
    "eqdeeprx": dict(minutes=15.0, batch=128, lr=2e-3, snr=(0.0, 30.0)),
    "transformer": dict(minutes=15.0, batch=128, lr=5e-4, snr=(0.0, 30.0)),
}


def train(name, tag="", **over):
    """The budget is wall-clock minutes or, if `steps` is given, a number of steps. Steps are the
    fairer budget for comparisons: they do not depend on the computer's speed, load or sleep.
    The learning rate schedule follows the used fraction of the budget."""
    link_name, kind, seed = RUNS[name]
    link, cfg = LINKS[link_name], {**DEFAULTS[kind], **{k: v for k, v in over.items() if v is not None}}
    torch.manual_seed(1000 + seed)
    net = build(kind, link)
    opt = (torch.optim.RMSprop if kind == "dnn" else torch.optim.Adam)(net.parameters(), lr=cfg["lr"])
    t0, step, log, run_loss = time.time(), 0, [], torch.zeros(())
    while (frac := step / cfg["steps"] if cfg.get("steps") else (time.time() - t0) / 60 / cfg["minutes"]) < 1:
        if kind == "dnn":
            lr = cfg["lr"] / 5 ** sum(frac > f for f in (0.5, 0.75, 0.9))
        else:
            lr = cfg["lr"] * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        lo, hi = cfg["snr"]
        loss = net.loss(simulate(link, cfg["batch"], lo + (hi - lo) * torch.rand(cfg["batch"])))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        run_loss += loss.detach()
        if step % 200 == 0:
            mean = run_loss.item() / 200
            log.append((step, mean))
            print(f"{name}{tag} step {step} loss {mean:.5f} lr {lr:.1e} {frac:.0%}", flush=True)
            run_loss = torch.zeros(())
    if cfg.get("steps"):
        cfg["minutes"] = round((time.time() - t0) / 60, 1)         # for the record
    CKPT.mkdir(exist_ok=True)
    torch.save(dict(state=net.state_dict(), link=link.to_dict(), kind=kind, seed=seed, cfg=cfg, steps=step, log=log),
               CKPT / f"{name}{tag}.pt")
    print(f"{name}{tag} done: {step} steps", flush=True)
    return net


def load(name, tag=""):
    link_name, kind, _ = RUNS[name]
    ck = torch.load(CKPT / f"{name}{tag}.pt", weights_only=True, map_location=torch.get_default_device())
    assert ck["link"] == LINKS[link_name].to_dict(), f"{name}: checkpoint was trained on a different link"
    net = build(kind, LINKS[link_name])
    net.load_state_dict(ck["state"])
    return net.eval(), ck
