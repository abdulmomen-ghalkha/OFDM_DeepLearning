# Deep learning receivers for OFDM and MIMO-OFDM

This repository builds on top of the paper

> H. Ye, G. Y. Li and B.-H. F. Juang, "Power of Deep Learning for Channel Estimation and Signal
> Detection in OFDM Systems," *IEEE Wireless Communications Letters*, 2018.
> [doi:10.1109/LWC.2017.2757490](https://doi.org/10.1109/LWC.2017.2757490),
> [arXiv:1708.08514](https://arxiv.org/abs/1708.08514)

The paper replaces channel estimation and detection in an OFDM receiver with one fully connected
network (DNN), and shows that it holds up better than LS and MMSE with few pilots, without a cyclic
prefix (CP) and under clipping. This repository implements that receiver and those experiments in
PyTorch.

It also compares that receiver with those of two recent papers that cite it:

> M. Honkala, D. Korpi, E. Raninen and J. M. J. Huttunen, "EqDeepRx: Learning a Scalable MIMO
> Receiver," arXiv preprint, 2026.
> [arXiv:2602.11834](https://arxiv.org/abs/2602.11834)

> Y. Kawai and R. Koodli, "A Unified Transformer Architecture for Low-Latency and Scalable Wireless
> Signal Processing," arXiv preprint, 2025.
> [arXiv:2508.17960](https://arxiv.org/abs/2508.17960)

**Added here**

- **CNN receiver** for the whole band and any antenna count, combining classical detection with a learned correction
- **MIMO**: 2x2 and 4x4 spatial multiplexing with QPSK and 16QAM, with linear and maximum-likelihood baselines
- **Receive diversity**: one network per receive antenna, with their outputs combined
- **Spectral efficiency** of every setup after pilot and CP overhead
- **Comparison with recent receivers** that cite the paper: EqDeepRx (2026) and a unified transformer (2025), also with unseen pilot sequences
- **A 16-pilot case and stronger baselines**: MMSE with the true channel statistics, and LS limited to the channel length

## Use

```
pip install -r requirements.txt
python run.py list                                  # all configured runs
python run.py train --model cnn --minutes 9         # or --model dnn, or run names such as p64_dnn
python run.py train mimo2_qpsk_dnn --minutes 40     # this one needs longer
python run.py train p8_eqdeeprx --steps 20000        # or --model transformer; independent of the computer's speed
python run.py eval                                  # all links; or name some: p64 diversity; --quick = 10x fewer frames
python run.py plot                                  # figures into results/figures/
python -m pytest tests
```

A CUDA build of PyTorch is used if present (`--device cpu` overrides it for training, the variable
`OFDM_DEVICE=cpu` for everything). Trained networks are in `checkpoints/`, so `eval` works at once.
Every plotted number is in `results/summary.csv`.

| File | Content |
|---|---|
| `ofdm/phy.py` | transmitter, channel, noise, clipping |
| `ofdm/classical.py` | LS and MMSE estimation, linear and maximum-likelihood (ML) detection |
| `ofdm/models.py` | the DNN and the CNN |
| `ofdm/sota.py` | EqDeepRx and the transformer |
| `ofdm/diversity.py` | N receive antennas, one network per antenna |
| `ofdm/experiments.py` | every link and training run |

## Setup

64 subcarriers; frames of one pilot symbol and one data symbol; an ETU-type
channel with nine paths and delays up to 15 samples, normalised to unit power and redrawn for every
frame (the paper uses WINNER II channels); CP of 16 samples. SNR is per receive antenna. MIMO antennas share the pilot comb.

- **DNN**: the paper's network (256-500-250-120-16, sigmoid + MSE). Input is the raw time
  signal, output is the 16 bits of subcarriers 8-15; a full receiver needs eight such networks. Trained at 25 dB with RMSProp for
  about 18,000 steps (94,000 for MIMO).
- **CNN**: a residual 1-D CNN over the subcarriers for the whole band. It starts from an LS estimate
  and linear detection and learns a correction, so it is a hybrid, not a purely learned receiver.
- **MMSE**: is given the exact average delay profile and noise level. The networks are not given the
  profile, but they are trained on channels that follow it.
- **LS** in the tables and MIMO figures fits a channel of at most 16 samples, which is stronger than
  plain interpolation. The other figures show the interpolated version.

## Results

Bit error rate (BER) on subcarriers 8-15: 40,000 frames per point for one antenna, 10,000 for MIMO.

### One antenna, 30 dB

| | LS | MMSE | DNN | CNN |
|---|---|---|---|---|
| 64 pilots | 0.00066 | **0.00060** | 0.00084 | 0.00067 |
| 16 pilots | 0.0010 | **0.0008** | 0.0011 | 0.0010 |
| 8 pilots | 0.202 | 0.134 | 0.074 | **0.024** |
| No CP | 0.060 | 0.054 | **0.0050** | 0.017 |
| Clipping at 1 dB | 0.0060 | 0.0041 | **0.0013** | 0.0040 |

With enough pilots and an undistorted signal, the networks come close to MMSE but do not beat it.
They win when the classical model breaks down: too few pilots, no CP, or clipping. The DNN reaches
this only with the pilot sequence it was trained on, see [below](#unseen-pilot-sequences).

![pilots](results/figures/3_pilots.png)
![cp and clipping](results/figures/4_cp_and_clipping.png)

### Receive diversity

Three DNNs that vote on the same received signal share one fade and one noise sample, so this is
model averaging, not diversity. Diversity needs independently faded
copies. N receive antennas provide them from a single transmission, at no cost in spectrum.

| 64 pilots | 10 dB | 15 dB | 20 dB |
|---|---|---|---|
| 1 antenna, 1 DNN | 0.053 | 0.018 | 0.0062 |
| 1 antenna, 3 DNNs vote | 0.051 | 0.018 | 0.0060 |
| 3 antennas, 3 DNNs vote | 0.0083 | 0.0010 | 0.00012 |
| 3 antennas, DNN outputs added | 0.0032 | 0.00016 | < 0.00001 |
| 3 antennas, CNN outputs added | 0.0014 | 0.00005 | < 0.00001 |
| 3 antennas, MMSE + maximum ratio combining | 0.0011 | 0.00005 | < 0.00001 |

The single-antenna networks are reused without retraining. Part of the gain is not diversity but the
extra power that three antennas collect (4.8 dB).

![diversity](results/figures/5_diversity.png)

### MIMO

| BER at 20 dB | LS + linear | MMSE + linear | MMSE + ML | DNN | CNN |
|---|---|---|---|---|---|
| 2x2 QPSK | 0.0134 | 0.0104 | **0.0013** | 0.0122 | 0.0053 |
| 2x2 16QAM | 0.054 | 0.044 | **0.024** | - | 0.050 |
| 4x4 16QAM | 0.074 | **0.061** | - | - | 0.072 |

ML detection is not run for 4x4 16QAM because its search space is too large. The 2x2 DNN needed
94,000 training steps; after 3,300 it was still at 0.17. It levels off near 0.006 at high SNR.

![mimo](results/figures/6_mimo_ber.png)

### Comparison with recent receivers

The two papers are cited in full at the top.

- **EqDeepRx** (Honkala et al., [arXiv:2602.11834](https://arxiv.org/abs/2602.11834)): learned channel denoising, two classical
  equalisers, then a network applied to each MIMO layer. 116,000 parameters.
- **Transformer** (Kawai and Koodli, [arXiv:2508.17960](https://arxiv.org/abs/2508.17960)): works directly on the received samples without a channel estimate. 564,000 parameters.

No official code was found, so both are rebuilt from the papers and adapted to this link; `ofdm/sota.py`
lists every change. The numbers below are for these versions, not for the original systems.
They and the CNN (173,000 to 187,000 parameters) are trained for 20,000 steps of 128 frames. The CNN results in the other
sections come from a shorter training. The DNN is trained as described in Setup.

BER at 20 dB; bold marks the best, and results within its statistical error:

| | 8 pilots | No CP | Clipping | 2x2 QPSK | 2x2 16QAM |
|---|---|---|---|---|---|
| MMSE + linear | 0.138 | 0.0588 | 0.0126 | 0.0104 | 0.0439 |
| MMSE + ML | - | - | - | **0.0013** | **0.0240** |
| DNN (Ye et al.) | 0.0842 | 0.0116 | **0.0098** | 0.0122 | - |
| Transformer | **0.0127** | 0.0150 | 0.0104 | 0.0110 | 0.0957 |
| EqDeepRx | 0.0164 | **0.0065** | **0.0099** | 0.0072 | 0.0464 |
| CNN (ours) | 0.0158 | 0.0127 | 0.0112 | 0.0036 | 0.0476 |

- **8 pilots**: all three newer receivers are far ahead of MMSE and the DNN. The transformer is best.
- **No CP**: EqDeepRx has about half the errors of the next best receiver.
- **Clipping**: the learned receivers differ little; the DNN curve lies under the EqDeepRx curve.
- **2x2**: MMSE with ML detection remains best. The CNN is the best learned receiver for QPSK. For 16QAM no learned
  receiver beats even the linear detector, and the transformer probably needs longer training.

![recent receivers](results/figures/9_recent_receivers.png)

#### Unseen pilot sequences

Every receiver above was trained and tested with one fixed pilot sequence. Here the sequence changes
in the test only. BER at 20 dB, training sequence → other sequences (10,000 frames):

| | 8 pilots | No CP | Clipping | 2x2 QPSK | 2x2 16QAM |
|---|---|---|---|---|---|
| MMSE + linear | 0.138 → 0.139 | 0.0587 → 0.0633 | 0.0130 → 0.0109 | 0.0107 → 0.0103 | 0.0442 → 0.0441 |
| DNN (Ye et al.) | 0.0832 → 0.480 | 0.0111 → 0.507 | 0.0099 → 0.507 | 0.0123 → 0.518 | - |
| Transformer | 0.0132 → 0.181 | 0.0151 → 0.212 | 0.0105 → 0.230 | 0.0110 → 0.322 | 0.0963 → 0.375 |
| EqDeepRx | 0.0164 → 0.0173 | 0.0067 → 0.0431 | 0.0099 → 0.0143 | 0.0072 → 0.0071 | 0.0462 → 0.0465 |
| CNN (ours) | 0.0157 → 0.0159 | 0.0126 → 0.0294 | 0.0112 → 0.0124 | 0.0037 → 0.0036 | 0.0473 → 0.0470 |

- **The DNN** is never told the pilots, so it only works with the sequence it was trained on.
- **The transformer** is given the pilots but has seen only one sequence, so it fails as well.
- **EqDeepRx and the CNN** start from an LS estimate, which removes the pilots. With undistorted signals they keep
  their performance. Without a CP both lose much of their gain, and EqDeepRx loses its lead to the CNN. Under
  clipping both end up no better than MMSE.

So part of the gains without a CP and under clipping comes from knowing the pilot sequence in advance.
Training on random sequences might change this; it has not been tested here.

![unseen pilots](results/figures/10_unseen_pilots.png)

### Spectral efficiency (bit/s/Hz)

This is an achievable rate with ideal coding, after subtracting pilot and CP overhead. CNN receiver:

| | 10 dB | 20 dB | 30 dB |
|---|---|---|---|
| 1x1 QPSK, 64 pilots (paper's setup) | 0.67 | 0.78 | 0.80 |
| 1x1 QPSK, 64 pilots, no CP | 0.77 | 0.94 | 0.95 |
| 1x1 QPSK, 16 pilots | 1.11 | 1.36 | 1.40 |
| 2x2 QPSK | 1.76 | 2.34 | 2.39 |
| 2x2 16QAM | 2.00 | 4.02 | 4.70 |
| 2x2 16QAM, no CP | 1.48 | 2.14 | 2.15 |
| 4x4 16QAM | 2.34 | 4.88 | 6.17 |

The gain comes from more antennas, 16QAM and data on unused pilot subcarriers, not from the CNN:
MMSE receivers reach similar or higher values in 16QAM MIMO with a CP. Dropping the CP pays off for
1x1 QPSK but not for 2x2 16QAM, where the interference costs more than the CP saves.

![spectral efficiency](results/figures/7_spectral_efficiency.png)
