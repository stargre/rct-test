"""One fixed common grid; no adaptive depth choice from the held-out labels."""

from itertools import combinations

import numpy as np
import pandas as pd
from PIL import Image

from .ingest import KEY

NAMES = ["F04", "F12", "K04", "K12"]
GRID = np.arange(13) / 10


def targets(f):
    """f[..., t] on grid 0..1.2 mm. F is raw or tared per run, K is a secant."""
    return np.stack(
        [
            f[..., 4],
            f[..., 12],
            (f[..., 4] - f[..., 0]) / 0.4,
            (f[..., 12] - f[..., 8]) / 0.4,
        ],
        axis=-1,
    )


def signs(y, eps):
    return (y > eps).astype(int) - (y < -eps).astype(int)


def separate(materials, seed):
    m = np.array(sorted(set(materials)))
    if len(m) < 12:
        raise ValueError("Need >=12 distinct materials; web demo is audit-only.")
    np.random.default_rng(seed).shuffle(m)
    n = max(3, round(len(m) / 6))
    return {
        a: ("test" if j < n else "val" if j < 2 * n else "train")
        for j, a in enumerate(m)
    }


def grid_data(df, mode, seed, out, sensor=None):
    records = []
    images = []
    force = []
    for key, g in df.groupby(KEY):
        if sensor is not None and key[1] != sensor:
            continue
        k = g.set_index("depth_mm").reindex(GRID)
        if k.force_n.isna().any():
            continue
        records.append(key)
        images.append(k.image.to_list())
        force.append(k.force_n.to_numpy(float))
    meta = pd.DataFrame(records, columns=KEY)
    split = separate(meta.material, seed)
    meta["split"] = meta.material.map(split)
    meta.to_csv(out / "split.csv", index_label="seq")
    f = np.stack(force)
    if mode == "increment":
        f = f - f[:, 0:1]
    return meta, np.asarray(images), f


def pairs(meta, f, seed, cap=None):
    rng = np.random.default_rng(seed)
    rows = []
    for (split, s, p), g in meta.groupby(["split", "sensor", "position"]):
        pool = list(combinations(g.index, 2))
        if cap and split == "train" and len(pool) > cap:
            pool = [pool[j] for j in rng.choice(len(pool), size=cap, replace=False)]
        for a, b in pool:
            if rng.random() < 0.5:
                a, b = b, a
            ma, mb = meta.material[a], meta.material[b]
            if ma == mb:
                raise ValueError("Duplicate trial in group")
            rows.append((split, s, p, a, b, ma, mb))
    d = pd.DataFrame(rows, columns="split sensor position i j A B".split())
    if set(d.split) != {"test", "val", "train"}:
        raise ValueError("Insufficient same-sensor/position pairs across splits")
    t = targets(f)
    return d, t[d.i] - t[d.j]


def flip_mask(y):
    return y[:, 0] * y[:, 1] == -1


def sensitivity(d, delta, eps, out):
    """Each row is a comparison within one sensor and one position, not an independent material."""
    rows = []
    for k, g in d.groupby("split"):
        for fac in (0.5, 1, 2):
            y = signs(delta[g.index], eps * fac)
            flip = flip_mask(y)
            eligible = y[:, 0] * y[:, 1] != 0
            by = {}
            for a, b, sg, rev, ok in zip(g.A, g.B, y[:, 0], flip, eligible):
                bucket = by.setdefault(tuple(sorted([a, b])), [])
                if ok:
                    bucket.append((sg if a < b else -sg) if rev else 0)
            consistent = sum(
                len(v) >= 2 and v[0] != 0 and len(set(v)) == 1 for v in by.values()
            )
            rows.append(
                dict(
                    split=k,
                    tolerance_factor=fac,
                    rows=len(g),
                    unique_pairs=len(by),
                    directional=int(eligible.sum()),
                    flips=int(flip.sum()),
                    flip_fraction=flip.sum() / eligible.sum()
                    if eligible.any()
                    else np.nan,
                    comparable_twice=sum(len(v) >= 2 for v in by.values()),
                    consistent_across_available_contexts=consistent,
                )
            )
    pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)


def encode_images(paths, root, device, dino=None):
    """Independent of force, identities and metadata. Never feed paths to predictors."""
    import torch

    if dino:
        from transformers import AutoImageProcessor, AutoModel

        processor = AutoImageProcessor.from_pretrained(dino)
        net = AutoModel.from_pretrained(dino).eval().to(device)

    def load(p):
        path = (root / p).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Path outside image root")
        with Image.open(path) as im:
            return im.convert("RGB")

    flat = paths.ravel()
    batch = []
    for i in range(0, len(flat), 32):
        ims = [load(p) for p in flat[i : i + 32]]
        if dino:
            with torch.inference_mode():
                x = processor(images=ims, return_tensors="pt").to(device)
                v = net(**x).last_hidden_state
                batch.append(torch.cat([v[:, 0], v[:, 1:].mean(1)], 1).cpu().numpy())
        else:
            x = np.stack([np.array(im.resize((8, 8)), np.float32) / 255 for im in ims])
            batch.append(x.reshape(len(ims), -1))
    z = np.concatenate(batch).reshape(*paths.shape, -1)
    return np.concatenate([z, z - z[:, :1]], axis=2)


def features(paths, root, meta, device, dino):
    x = encode_images(paths, root, device, dino)
    train = x[meta.split == "train"]
    mean = train.mean(axis=(0, 1))
    scale = train.std(axis=(0, 1)).clip(0.001)
    return ((x - mean) / scale).clip(-10, 10), mean, scale


def holdout_permutation(meta, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(meta))
    for _, g in meta.groupby(["split", "sensor", "position"]):
        perm = rng.permutation(g.index)
        idx[perm] = np.roll(perm, 1)
    return idx
