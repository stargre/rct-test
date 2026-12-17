"""Read the official Parquet shards. No labels enter the frame representation."""

import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SPLITS = [
    "train",
    "validation_unseen_matched",
    "test_unseen_matched",
    "test_unseen_related",
]
COUNTS = [1008, 60, 54, 48]
FIELDS = ["object", "region", "force_level", "motion", "interaction_id", "frame_num"]
MOTIONS = ["sliding", "rotation"]
FRAMES = 120


def feature(raw):
    with Image.open(io.BytesIO(raw)) as im:
        im.draft("RGB", (64, 48))
        a = (
            np.asarray(
                im.convert("RGB").resize((64, 48), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            / 255
        )
    # Preserve absolute color and local contrast, including spatial derivatives.
    gray = a.mean(-1)
    v, h = np.gradient(gray)
    cells = np.dstack((a, abs(v), abs(h))).reshape(8, 6, 8, 8, 5)
    return np.concatenate([cells.mean((1, 3)), cells.std((1, 3))], axis=-1).ravel()


def read_split(paths, split, frames, seen):
    selected = set(np.linspace(1, FRAMES, frames, dtype=int))
    groups = defaultdict(dict)
    info = {}
    for path in paths:
        print("Reading", path, flush=True)
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=256, columns=FIELDS + ["image"]
        ):
            for row in batch.to_pylist():
                key = row["interaction_id"]
                n = int(row["frame_num"])
                labels = (
                    row["object"],
                    row["region"],
                    int(row["force_level"]) - 1,
                    MOTIONS.index(row["motion"]),
                )
                if (
                    not key
                    or labels[2] not in range(3)
                    or info.setdefault(key, labels) != labels
                    or n in groups[key]
                ):
                    raise ValueError(
                        f"Invalid label or duplicate frame: {split} {key} {n}"
                    )
                raw = row["image"]["bytes"]
                if not raw:
                    raise ValueError(f"Empty image {key}:{n}")
                groups[key][n] = (
                    hashlib.sha256(raw).digest(),
                    feature(raw) if n in selected else None,
                )
    for key, g in sorted(groups.items()):
        if sorted(g) != list(range(1, FRAMES + 1)):
            raise ValueError(f"Incomplete sequence {split}/{key}: {len(g)}")
        digest = hashlib.sha256(b"".join(g[i][0] for i in sorted(g))).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate sequence {key}, {seen[digest]}")
        seen[digest] = split + "/" + key
        obj, region, y, m = info[key]
        yield (
            dict(split=split, id=key, obj=obj, region=region, y=y, m=m, sha256=digest),
            np.stack([g[i][1] for i in sorted(selected)]),
        )


def prepare(root, out, frames=16, fixture=False):
    if not 3 <= frames <= 120:
        raise ValueError("frames must be 3..120")
    meta = []
    X = []
    seen = {}
    root = Path(root)
    for s, total in zip(SPLITS, COUNTS):
        paths = sorted((root / "data").glob(s + "-*.parquet"))
        if not paths:
            raise FileNotFoundError(f"Missing {root}/data/{s}-*.parquet")
        before = len(meta)
        for row, x in read_split(paths, s, frames, seen):
            X.append(x)
            meta.append(row)
        n = len(meta) - before
        if not fixture and n != total:
            raise ValueError(f"{s}: expected {total}, found {n}")
        print(s, n, "interactions", flush=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, x=np.stack(X), meta=json.dumps(meta), fixture=fixture)
    tmp.replace(out)
