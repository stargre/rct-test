"""Make a synthetic integration fixture or import the single-material RCT web demo."""

import argparse
import concurrent.futures
import json
import re
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from PIL import Image

BASE = "https://faerber-lab.github.io/RCT/"


def fetch(url):
    for n in range(3):
        try:
            with urlopen(url, timeout=30) as r:
                return r.read()
        except OSError:
            if n == 2:
                raise
            time.sleep(n + 1)


def official(dest, force_only):
    page = fetch(BASE).decode()
    data = json.loads(re.search(r"var DATA = (\{[^\n]*\});", page)[1])
    rows = []

    def get(rel):
        path = dest / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(fetch(BASE + rel))
        with Image.open(path) as img:
            img.load()

    for p, scan in data.items():
        for s, series in scan.items():
            for j, (z, f) in enumerate(zip(series["z"], series["f"], strict=True)):
                rel = f"static/data/material_0701420/tactile_data/position_{p}/sensor_{s}/frame_{j:02d}.webp"
                rows.append(["0701420", s, p, round(series["z"][0] - z, 5), f, rel])
    if not force_only:
        with concurrent.futures.ThreadPoolExecutor(6) as ex:
            list(ex.map(get, [r[-1] for r in rows]))
    return rows


def synth(dest):
    rng = np.random.default_rng(12)
    rows = []
    y, x = np.mgrid[-1:1:48j, -1:1:48j]
    for i in range(30):
        k = 0.55 + (i % 6) * 0.35
        b = (5 - i % 6) * 1.8 + (i // 6) * 2.1
        texture = rng.normal(0, 3, (48, 48))
        for p in range(2):
            for j in range(16):
                d = j / 10
                force = 1 + k * d + b * max(d - 0.55, 0) ** 2 + rng.normal(0, 0.025)
                gel = (
                    50
                    + texture
                    + force * 24 * np.exp(-3 * (x * x + (y - p * 0.05) ** 2))
                )
                rel = f"fixture/{i}/{p}/{j}.png"
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.uint8(gel.clip(0, 255))).save(dest / rel)
                rows.append([f"syn{i:02}", 1, p, d, force, rel])
    return rows


def main():
    a = argparse.ArgumentParser()
    a.add_argument("source", choices=["web", "synthetic"])
    a.add_argument("dest", type=Path)
    a.add_argument("--force-only", action="store_true")
    args = a.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    marker = args.dest / "SOURCE"
    if marker.exists() and marker.read_text() != args.source:
        raise ValueError("Use a separate folder")
    marker.write_text(args.source)
    rows = (
        official(args.dest, args.force_only)
        if args.source == "web"
        else synth(args.dest)
    )
    df = pd.DataFrame(
        rows, columns="material sensor position depth_mm force_n image".split()
    )
    df.to_csv(args.dest / "frames.csv", index=False)
    print(args.source, len(df), "frames", df.material.nunique(), "materials")


if __name__ == "__main__":
    main()
