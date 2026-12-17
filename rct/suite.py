"""Run the same model comparisons over paired splits, keeping each split separate."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main():
    a = argparse.ArgumentParser(allow_abbrev=False)
    a.add_argument("root", type=Path)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--splits", default="42,1024,2026")
    a.add_argument("--seeds", default="42")
    a.add_argument("--modes", default="increment,raw")
    args, extra = a.parse_known_args()
    if any(
        x.split("=")[0] in ["--out", "--mode", "--split-seed", "--seed"] for x in extra
    ):
        a.error("Use --splits, --seeds, --modes for the suite.")
    results = []
    args.out.mkdir(exist_ok=False, parents=True)
    for md in args.modes.split(","):
        if md not in ("raw", "increment"):
            a.error("Unknown mode")
        for split in args.splits.split(","):
            for seed in args.seeds.split(","):
                sub = args.out / f"{md}_split{int(split)}_train{int(seed)}"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "rct",
                        "run",
                        str(args.root),
                        "--mode",
                        md,
                        "--split-seed",
                        split,
                        "--seed",
                        seed,
                        "--out",
                        str(sub),
                        *extra,
                    ],
                    check=True,
                )
                m = pd.read_csv(sub / "metrics.csv")
                m["source"] = json.loads((sub / "config.json").read_text())["source"]
                results.append(
                    m.assign(mode=md, split_seed=int(split), train_seed=int(seed))
                )
                df = pd.concat(results)
                df.to_csv(args.out / "all.csv", index=False)
    keys = ["source", "mode", "model"]
    within = df.groupby(keys + ["split_seed"])[
        ["macro_f1", "nonredundant_f1", "accuracy", "flip_both_correct", "false_flip"]
    ].mean()
    within.groupby(level=keys).agg(["mean", "std", "count"]).to_csv(
        args.out / "summary.csv"
    )
    print("Summary:", args.out / "summary.csv")


if __name__ == "__main__":
    main()
