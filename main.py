import argparse
import datetime
from pathlib import Path

import torch

from bench import run
from language import probe
from prepare import prepare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "train", "all"])
    ap.add_argument("root", nargs="?", default="data/TouchEx")
    ap.add_argument("--cache", default="runs/features.npz")
    ap.add_argument(
        "--out", default="runs/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1024, 2026])
    ap.add_argument("--frames", type=int, default=16, help="only used during prepare")
    args = ap.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        ap.error("positive epochs and unique seeds required")
    torch.set_num_threads(3)
    if args.action != "train":
        prepare(args.root, args.cache, args.frames)
    if args.action != "prepare":
        if not Path(args.cache).exists():
            ap.error("Missing cache. Run bash run.sh prepare first.")
        print("device", args.device, "output", args.out, flush=True)
        run(args.cache, args.out, args.seeds, args.epochs, args.device)
        probe(args.out)


if __name__ == "__main__":
    main()
