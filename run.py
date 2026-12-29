"""Command line: python run.py {list,train,eval,plot}. See README.md."""
import argparse
import os
import subprocess
import sys
import time
from ofdm.experiments import LINKS, RUNS


def select(names, model):
    bad = [n for n in names if n not in RUNS]
    if bad:
        sys.exit(f"unknown run(s) {bad}; see: python run.py list")
    return [n for n in (names or RUNS) if model in (None, RUNS[n][1])]


def train(a):
    todo = select(a.runs, a.model)
    env = {**os.environ, **({"OFDM_DEVICE": a.device} if a.device else {}),
           **({"OFDM_THREADS": str(a.threads)} if a.threads else {})}
    if a.jobs == 1 or len(todo) == 1:
        os.environ.update(env)
        from ofdm.train import train as fit
        for n in todo:
            fit(n, minutes=a.minutes, steps=a.steps)
        return
    # one process per run, at most --jobs at a time. Each process needs 1 GB of memory or more
    # (several GB with a CUDA build of PyTorch), so keep --jobs small.
    active, failed = {}, []
    while todo or active:
        while todo and len(active) < a.jobs:
            n = todo.pop(0)
            extra = [x for k in ("minutes", "steps") if getattr(a, k) for x in (f"--{k}", str(getattr(a, k)))]
            active[n] = subprocess.Popen([sys.executable, __file__, "train", n, *extra], env=env, stdin=subprocess.DEVNULL)
        time.sleep(1)
        for n in [n for n, p in active.items() if p.poll() is not None]:
            if active.pop(n).returncode:
                failed.append(n)
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show every configured run")
    t = sub.add_parser("train", help="train receivers (default: all)")
    t.add_argument("runs", nargs="*")
    t.add_argument("--model", choices=["dnn", "cnn", "eqdeeprx", "transformer"])
    t.add_argument("--minutes", type=float, help="training time per run")
    t.add_argument("--steps", type=int, help="train this many steps instead of a set time")
    t.add_argument("--jobs", type=int, default=1, help="runs in parallel")
    t.add_argument("--device", choices=["cpu", "cuda"])
    t.add_argument("--threads", type=int, help="CPU threads per run")
    e = sub.add_parser("eval", help="simulate BER and spectral efficiency, write results/")
    e.add_argument("parts", nargs="*", help="link names, e.g. p64 mimo2_qpsk (default: all)")
    e.add_argument("--quick", action="store_true", help="10x fewer frames")
    sub.add_parser("plot", help="draw figures from results/")
    a = ap.parse_args()
    if a.cmd == "list":
        for n, (l, m, s) in RUNS.items():
            print(f"{n:24} {m} seed={s} {LINKS[l]}")
    elif a.cmd == "train":
        train(a)
    elif a.cmd == "eval":
        from ofdm.evaluate import main
        main(a.parts, a.quick)
    else:
        from ofdm.plots import main
        main()
