"""Monte Carlo evaluation: BER and achievable spectral efficiency of every receiver.

All receivers of a link are tested on the same frames. BER is counted on the data symbol, on
subcarriers 8-15 (`ber`, the group the DNN predicts) and on the whole band (`ber_full`).
Spectral efficiency is Nt * mu * GMI * data fraction * K/(K+CP). GMI is the achievable rate of
bit-wise decoding, computed from the LLRs with the best single scaling per SNR, so a receiver is
not penalised for LLRs that are merely mis-scaled.
"""
import csv
import json
import math
import torch
from .experiments import LINKS, MIMO, RUNS, SISO
from .models import DNN
from .train import CKPT, ROOT, load
from .classical import estimate, ml_detect, mmse_detect
from .phy import modulate, simulate

OUT = ROOT / "results"
SNRS = [2.5 * i for i in range(13)]
SCALES = torch.logspace(-6, 0.5, 66)                          # wide: some LLRs are far too confident
BATCH = 1000


def classical_methods(link):
    if link.nt == 1:
        return ["none", "ls-linear", "ls-spline", "ls-dft", "lmmse", "perfect"]
    m = ["ls-dft", "lmmse", "perfect"]
    return m + ["lmmse+ml", "perfect+ml"] if link.mu * link.nt <= 8 else m


def distortion_power(link):
    """Average interference (no CP) or clipping noise per subcarrier. Classical receivers get this
    added to the noise power; otherwise they would be overconfident at high SNR."""
    if link.cp >= 15 and link.clip_db is None:
        return 0.0
    s = simulate(link, 4000, 100.0)
    X = modulate(s["bits"], link.mu)[:, -1] / math.sqrt(link.nt)
    ref = torch.einsum("brtk,btk->brk", s["H"], X)
    Y = s["Y"][:, -1]
    gain = (ref.conj() * Y).sum() / (ref.abs() ** 2).sum()
    return ((Y - gain * ref).abs() ** 2).mean().item()


class Score:
    def __init__(self):
        self.e, self.e2, self.full, self.n, self.g = 0.0, 0.0, 0.0, 0, 0.0

    def add(self, link, llr, bits, soft=True):
        err = ((llr > 0) != (bits > 0.5))[:, -1].double()
        per = err[:, :, DNN.band].mean((1, 2, 3))
        self.e += per.sum(); self.e2 += (per ** 2).sum(); self.full += err.mean((1, 2, 3)).sum()
        self.n += len(per)
        if soft:
            m = link.data_mask
            z = (llr * (1 - 2 * bits)).transpose(2, 3)[:, m]       # positive = wrong
            self.g += torch.stack([torch.nn.functional.softplus(s * z).mean() for s in SCALES]) * len(per)
        else:
            self.g = None

    def result(self, link):
        p = (self.e / self.n).item()
        se = math.sqrt(max((self.e2 / self.n).item() - p * p, 0) / self.n)   # frames are independent
        r = dict(ber=p, stderr=se)
        if self.g is not None:
            gmi = max(0.0, 1 - (self.g / self.n).min().item() / math.log(2))
            r |= dict(ber_full=(self.full / self.n).item(), gmi=gmi, se=link.nominal_se * gmi)
        return r


@torch.no_grad()
def evaluate(name, frames):
    link = LINKS[name]
    nets, info = {}, {}
    for run, (l, kind, seed) in RUNS.items():
        # "_20k": the CNN trained for as many steps as the receivers in sota.py, for a fair comparison
        for tag in ("", "_20k"):
            if l != name or not (CKPT / f"{run}{tag}.pt").exists():
                continue
            key = kind + (f"-seed{seed}" if seed else "") + tag.replace("_", "-")
            nets[key], ck = load(run, tag)
            info[key] = dict(steps=ck["steps"], minutes=ck["cfg"]["minutes"], batch=ck["cfg"]["batch"],
                             parameters=sum(p.numel() for p in nets[key].parameters()))
    dnns = [k for k in nets if k.startswith("dnn")]
    curves, extra = {}, distortion_power(link)
    for snr in SNRS:
        torch.manual_seed(int(snr * 10) + 77)                      # not a training seed
        score = {}
        for _ in range(frames // BATCH):
            sim = simulate(link, BATCH, snr)
            put = lambda k, llr, soft=True: score.setdefault(k, Score()).add(link, llr, sim["bits"], soft)
            est, n0 = {}, sim["n0"] + extra
            for m in classical_methods(link):
                e, _, det = m.partition("+")
                if e not in est:
                    est[e] = estimate(link, {**sim, "n0": n0}, e)
                put(m, ml_detect(link, sim["Y"], est[e], n0) if det
                    else mmse_detect(link, sim["Y"], est[e], n0)[0])
            out = {k: net(sim) for k, net in nets.items()}
            for k, z in out.items():
                put(k, z, soft=not k.startswith("dnn"))
            if len(dnns) == 3:                                     # voting on one received signal
                put("dnn-majority", torch.stack([torch.sign(out[k]) for k in dnns]).sum(0), False)
        for k, s in score.items():
            curves.setdefault(k, []).append(s.result(link))
        print(name, snr, {k: f"{v[-1]['ber']:.2e}" for k, v in curves.items()}, flush=True)
    return dict(link=link.to_dict(), nominal_se=link.nominal_se, frames=frames, distortion_power=extra, snr_db=SNRS, networks=info, curves=curves)


@torch.no_grad()
def unseen_pilots(frames, snr=20.0, group=250):
    """BER with the pilot sequence used in training and with random ones, a new one every `group` frames."""
    out = {}
    for name, link in LINKS.items():
        nets = {k + t.replace("_", "-"): load(r, t)[0] for r, (l, k, seed) in RUNS.items() if l == name and seed == 0
                for t in ("", "_20k") if (CKPT / f"{r}{t}.pt").exists()}
        if "transformer" not in nets:
            continue
        trained, extra = link.pilot_symbols, distortion_power(link)
        out[name] = {}
        try:
            for mode in ("trained", "unseen"):
                torch.manual_seed(5)
                score = {}
                for _ in range(frames // group):
                    if mode == "unseen":
                        link.__dict__["pilot_symbols"] = modulate(torch.randint(0, 2, (link.K, 2)), 2)
                    sim = simulate(link, group, snr)
                    n0 = sim["n0"] + extra
                    z = {k: net(sim) for k, net in nets.items()}
                    z["lmmse"] = mmse_detect(link, sim["Y"], estimate(link, {**sim, "n0": n0}, "lmmse"), n0)[0]
                    for k, v in z.items():
                        score.setdefault(k, Score()).add(link, v, sim["bits"], soft=False)
                out[name][mode] = {k: v.result(link) for k, v in score.items()}
                print("pilots", name, mode, {k: f"{v['ber']:.2e}" for k, v in out[name][mode].items()}, flush=True)
        finally:
            link.__dict__["pilot_symbols"] = trained
    return dict(snr_db=snr, frames=frames, links=out)


def evaluate_diversity(frames):
    """BER with 1-4 receive antennas on the 64-pilot link (see diversity.py)."""
    from .diversity import receivers
    link = LINKS["p64"]
    nets = {k: load(r)[0] for k, r in (("dnn", "p64_dnn"), ("dnn-seed1", "p64_dnn_s1"), ("dnn-seed2", "p64_dnn_s2"), ("cnn", "p64_cnn"))}
    curves = {}
    for snr in SNRS:
        torch.manual_seed(int(snr * 10) + 77)
        score = {}
        for _ in range(frames // 500):                             # small batches: four antennas each
            sim, out = receivers(nets, 500, snr)
            for (k, n), z in out.items():
                score.setdefault(f"{k}/{n}", Score()).add(link, z, sim["bits"], soft=k in ("lmmse", "cnn"))
        for k, s in score.items():
            curves.setdefault(k, []).append(s.result(link))
        print("diversity", snr, {k: f"{v[-1]['ber']:.2e}" for k, v in curves.items()}, flush=True)
    return dict(link=link.to_dict(), nominal_se=link.nominal_se, frames=frames, snr_db=SNRS, curves=curves)


def channel_example():
    """One channel at 20 dB, estimated from 64, 16 and 8 pilots (Figures 4.4 and 4.6)."""
    out = {}
    for name in ("p64", "p16", "p8"):
        torch.manual_seed(11)
        sim = simulate(SISO[name], 1, 20.0)
        db = lambda H: (20 * torch.log10(H[0, 0, 0].abs())).tolist()
        out[name] = {m: db(estimate(SISO[name], sim, m)) for m in ("perfect", "ls-linear", "lmmse")}
    return out


def main(parts=(), quick=False):
    OUT.mkdir(exist_ok=True)
    unknown = set(parts) - {*LINKS, "diversity", "unseen_pilots"}
    if unknown:
        raise SystemExit(f"unknown link(s) {sorted(unknown)}; choose from {[*LINKS, "diversity", "unseen_pilots"]}")
    (OUT / "channel_example.json").write_text(json.dumps(channel_example()))
    for name in parts or [*LINKS, "diversity", "unseen_pilots"]:
        frames = (10000 if name in MIMO else 40000) // (10 if quick else 1)
        res = (evaluate_diversity(frames) if name == "diversity" else
               unseen_pilots(frames // 4) if name == "unseen_pilots" else evaluate(name, frames))
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["link", "receiver", "snr_db", "ber", "ber_stderr", "ber_full_band", "gmi_per_bit", "spectral_efficiency"])
        for name in [*LINKS, "diversity"]:
            p = OUT / f"{name}.json"
            if p.exists():
                d = json.loads(p.read_text())
                for k, c in d["curves"].items():
                    for s, r in zip(d["snr_db"], c):
                        w.writerow([name, k, s, r["ber"], r["stderr"], r.get("ber_full", ""), r.get("gmi", ""), r.get("se", "")])
