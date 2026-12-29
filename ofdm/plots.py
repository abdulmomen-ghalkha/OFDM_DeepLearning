"""Figures from the JSON files in results/. Exact numbers are in results/summary.csv."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .train import ROOT

RES, FIG = ROOT / "results", ROOT / "results" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# one fixed colour and marker per receiver, in every figure
STYLE = {
    "none": ("No estimation", MUTED, "x", "-"),
    "ls-linear": ("LS, linear interp.", "#008a17", "v", "-"),
    "ls-spline": ("LS, spline interp.", "#257de0", "o", "-"),
    "ls-dft": ("LS + linear detector", "#257de0", "o", "-"),
    "lmmse": ("MMSE", "#00b894", "^", "-"),
    "dnn": ("DNN", "#f2a600", "D", "-"),
    "cnn": ("CNN", "#ee7fac", "P", "-"),
    "cnn-20k": ("CNN (ours)", "#ee7fac", "P", "-"),
    "eqdeeprx": ("EqDeepRx, 2026", INK, "o", "-"),
    "transformer": ("Transformer, 2025", "#a8321a", "s", "-"),
    "dnn-majority": ("3 DNNs, majority vote", "#6a4ce2", "*", "-"),
    "lmmse+ml": ("MMSE est. + ML detector", "#6a4ce2", "*", "-"),
    "perfect": ("Perfect channel knowledge", MUTED, None, "--"),
    "perfect+ml": ("Perfect channel + ML", MUTED, None, "--"),
}
TITLE = {
    "p64": "64 pilots", "p16": "16 pilots", "p8": "8 pilots", "nocp": "No cyclic prefix", "clip": "Clipping at 1 dB",
    "mimo2_qpsk": "2x2 QPSK", "mimo2_16qam": "2x2 16QAM", "mimo2_16qam_nocp": "2x2 16QAM, no CP", "mimo4_16qam": "4x4 16QAM",
}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 130})


def data(name):
    return json.loads((RES / f"{name}.json").read_text())


def draw(ax, d, keys, metric="ber", labels=None):
    for k in keys:
        if k not in d["curves"]:
            continue
        lab, col, mk, ls = STYLE[k]
        y = [r[metric] for r in d["curves"][k]]
        if metric != "se":
            y = [v if v > 0 else float("nan") for v in y]          # no errors seen: nothing to draw
        ax.plot(d["snr_db"], y, color=col, marker=mk, ls=ls, lw=1.5 if ls == "--" else 2, ms=8 if mk == "*" else 5.5,
                mec="white" if mk != "x" else col, mew=0.6 if mk != "x" else 1.5, label=(labels or {}).get(k, lab))


def panels(names, keys, fname, title, metric="ber", ylim=(1e-4, 1), labels=None, cols=None):
    cols = cols or len(names)
    rows = -(-len(names) // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(3.7 * cols + (0.6 if cols > 1 else 2.6), 3.5 * rows + 1.1), sharex=True,
                            sharey=metric != "se", squeeze=False, layout="constrained")
    for ax, n in zip(axs.flat, names):
        draw(ax, data(n), keys, metric, labels)
        ax.set_title(TITLE[n], fontsize=11, loc="left")
        if metric == "se":
            ax.set_ylim(0)
        else:
            ax.set_yscale("log"); ax.set_ylim(*ylim)
    for ax in axs.flat[len(names):]:
        ax.set_visible(False)
    for ax in axs.flat[max(0, len(names) - cols):len(names)]:
        ax.set_xlabel("SNR (dB)"); ax.tick_params(labelbottom=True)
    for ax in axs[:, 0]:
        ax.set_ylabel("Spectral efficiency (bit/s/Hz)" if metric == "se" else "Bit error rate")
    h = {}
    for ax in axs.flat:
        h |= {b: a for a, b in zip(*ax.get_legend_handles_labels())}
    fig.legend(h.values(), h.keys(), loc="outside lower center", ncols=min(len(h), {1: 2, 2: 3}.get(cols, 6)))
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.savefig(FIG / fname)
    plt.close(fig)


def channel():
    d = json.loads((RES / "channel_example.json").read_text())
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True, layout="constrained")
    for ax, (n, c) in zip(axs, d.items()):
        for k in ("ls-linear", "lmmse"):
            ax.plot(c[k], color=STYLE[k][1], lw=2, label=STYLE[k][0])
        ax.plot(c["perfect"], color=INK, lw=1.5, ls="--", label="True channel")
        ax.set_title(TITLE[n], fontsize=11, loc="left"); ax.set_xlabel("Subcarrier"); ax.set_ylim(-25, 10)
    axs[0].set_ylabel("Channel gain (dB)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    fig.suptitle("One channel estimated at 20 dB SNR", x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.savefig(FIG / "2_channel_estimates.png"); plt.close(fig)


def diversity():
    """Voting on one signal against real diversity from several receive antennas."""
    d = data("diversity")
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, layout="constrained")
    left = [("dnn/1", "1 antenna, 1 DNN", "#f2a600", "D", "-"), ("dnn-same-signal/1", "1 antenna, 3 DNNs vote", "#6a4ce2", "*", "-"),
            ("dnn-vote/3", "3 antennas, 3 DNNs vote", "#257de0", "o", "-"), ("dnn/3", "3 antennas, DNN outputs added", "#008a17", "v", "-"),
            ("lmmse/3", "3 antennas, MMSE + MRC", MUTED, None, "--")]
    blues = ["#9cc5f3", "#5c9fe8", "#257de0", "#124a8c"]           # one hue, light to dark: antenna count
    right = [(f"dnn/{n}", f"{n} antenna{'s' * (n > 1)}", c, m, "-") for n, c, m in zip((1, 2, 3, 4), blues, "Dsvo")]
    for ax, keys, title in zip(axs, (left, right), ("Ways to combine three DNNs", "DNN outputs added over N antennas")):
        for k, lab, col, mk, ls in keys:
            y = [r["ber"] if r["ber"] > 0 else float("nan") for r in d["curves"][k]]
            ax.plot(d["snr_db"], y, color=col, marker=mk, ls=ls, lw=2, ms=8 if mk == "*" else 5.5, mec="white", mew=0.6, label=lab)
        ax.set_yscale("log"); ax.set_ylim(1e-5, 1); ax.set_xlabel("SNR per antenna (dB)")
        ax.set_title(title, fontsize=11, loc="left"); ax.legend(loc="upper right", fontsize=9)
    axs[0].set_ylabel("Bit error rate")
    fig.suptitle("Receive diversity, 64 pilots", x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.savefig(FIG / "5_diversity.png"); plt.close(fig)


def unseen_pilots():
    """The same receivers with the pilot sequence of their training and with other sequences."""
    d = data("unseen_pilots")
    keys = ["lmmse", "dnn", "transformer", "eqdeeprx", "cnn-20k"]
    fig, axs = plt.subplots(1, len(d["links"]), figsize=(13, 3.4), sharey=True, sharex=True, layout="constrained")
    for ax, (n, c) in zip(axs, d["links"].items()):
        for i, k in enumerate(keys[::-1]):
            if k in c["trained"]:
                a, b = c["trained"][k]["ber"], c["unseen"][k]["ber"]
                ax.plot([a, b], [i, i], color="#bbbbbb", lw=2, zorder=1)
                ax.scatter(a, i, s=60, color="white", ec=STYLE[k][1], lw=2, zorder=2)
                ax.scatter(b, i, s=60, color=STYLE[k][1], ec="white", lw=0.8, zorder=3)
        ax.set_xscale("log"); ax.set_xlim(2e-3, 1); ax.set_title(TITLE[n], fontsize=11, loc="left")
        ax.set_yticks(range(len(keys)), [STYLE[k][0] for k in keys[::-1]], color=INK); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Bit error rate"); ax.margins(y=0.12)
    dot = lambda **k: plt.Line2D([], [], ls="", marker="o", ms=8, **k)
    fig.legend([dot(mfc="white", mec=MUTED, mew=2), dot(color=MUTED)], ["Pilot sequence used in training", "Other pilot sequences"],
               loc="outside lower center", ncols=2)
    fig.suptitle(f"Changing the pilot sequence, {d['snr_db']:g} dB SNR", x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.savefig(FIG / "10_unseen_pilots.png"); plt.close(fig)


def se_ladder():
    """CNN receiver on every link: which transmission setup carries most at each SNR."""
    links = [("p64", "1x1 QPSK, 64 pilots (Ye et al. setup)"), ("p16", "1x1 QPSK, 16 pilots"), ("mimo2_qpsk", "2x2 QPSK"),
             ("mimo2_16qam", "2x2 16QAM"), ("mimo2_16qam_nocp", "2x2 16QAM, no CP"), ("mimo4_16qam", "4x4 16QAM")]
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    fig, ax = plt.subplots(figsize=(8.6, 5), layout="constrained")
    for (n, lab), c, mk in zip(links, cols, "os^DPv"):
        d = data(n)
        y = [r["se"] for r in d["curves"]["cnn"]]
        ax.plot(d["snr_db"], y, color=c, marker=mk, lw=2, ms=5.5, mec="white", mew=0.6, label=lab)
        ax.annotate(f"{y[-1]:.1f}", (30, y[-1]), (7, 0), textcoords="offset points", va="center", color=INK)
    ax.set(xlabel="SNR (dB)", ylabel="Spectral efficiency (bit/s/Hz)", ylim=(0, None))
    ax.legend(loc="upper left")
    ax.set_title("Spectral efficiency with the CNN receiver, after pilot and CP overhead", loc="left", fontweight="semibold")
    fig.savefig(FIG / "7_spectral_efficiency.png"); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    panels(["p64"], ["none", "ls-linear", "ls-spline", "lmmse"], "1_estimators.png",
           "Classical estimators; both LS curves coincide", "ber_full", cols=1)
    channel()
    siso = ["ls-spline", "lmmse", "dnn", "cnn", "perfect"]
    panels(["p64", "p16", "p8"], siso, "3_pilots.png", "Fewer pilots (compare Ye et al., Fig. 3)")
    panels(["p64", "nocp", "clip"], siso, "4_cp_and_clipping.png",
           "CP removal and clipping, 64 pilots (compare Ye et al., Figs. 4 and 5)")
    diversity()
    mimo = ["mimo2_qpsk", "mimo2_16qam", "mimo2_16qam_nocp", "mimo4_16qam"]
    lab = {"lmmse": "MMSE est. + linear detector", "perfect": "Perfect channel + linear detector"}
    panels(mimo, ["ls-dft", "lmmse", "lmmse+ml", "dnn", "cnn", "perfect+ml"], "6_mimo_ber.png",
           "MIMO bit error rate", cols=2, labels=lab)
    se_ladder()
    panels(mimo, ["ls-dft", "lmmse", "lmmse+ml", "cnn", "perfect+ml"], "8_mimo_se_by_receiver.png",
           "MIMO spectral efficiency by receiver", "se", cols=2, labels=lab)
    panels(["p8", "nocp", "clip", "mimo2_qpsk", "mimo2_16qam"], ["lmmse", "lmmse+ml", "dnn", "transformer", "eqdeeprx", "cnn-20k"],
           "9_recent_receivers.png", "Recent receivers, tested with the pilot sequence used in training", cols=3,
           labels={"lmmse": "MMSE + linear detector", "lmmse+ml": "MMSE + ML detector", "dnn": "DNN (Ye et al.)"})
    unseen_pilots()
    print("figures written to", FIG)
