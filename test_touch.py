import csv
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

from bench import f1, pairs, partition, run
from prepare import SPLITS, prepare, read_split
from questions import answers
from language import probe, route


def fixture(path):
    rng = np.random.default_rng(42)
    d = path / "data"
    d.mkdir()
    for split in SPLITS:
        rows = []
        for obj in ["cup", "box"]:
            for y in range(1, 4):
                for m in ["sliding", "rotation"]:
                    for repeat in range(2 if split == "train" else 1):
                        raw = io.BytesIO()
                        Image.fromarray(
                            rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)
                        ).save(raw, "PNG")
                        for n in range(120):
                            rows.append(
                                dict(
                                    object=obj,
                                    region="side",
                                    force_level=str(y),
                                    motion=m,
                                    interaction_id=f"{obj}_{m}_{y}_{repeat}",
                                    frame_num=f"{n + 1:04d}",
                                    image={"bytes": raw.getvalue(), "path": None},
                                )
                            )
        rng.shuffle(rows)
        parts = [rows[:701], rows[701:]] if split == "train" else [rows]
        for j, chunk in enumerate(parts):
            pq.write_table(pa.Table.from_pylist(chunk), d / f"{split}-{j}.parquet")


class Tests(unittest.TestCase):
    def test_logic(self):
        self.assertEqual(answers(2, 0, 1), ["A", "B", "B", "否", "证据不足"])
        self.assertEqual(answers(1, 1, 1)[0], "同")
        self.assertEqual(f1(np.arange(3), np.arange(3), 3), 1)
        rows = [
            dict(obj=o, region="r", y=y, m=m, split="train")
            for o in "ab"
            for y in range(3)
            for m in range(2)
            for _ in range(2)
        ]
        idx = partition(rows)
        self.assertFalse(set(idx["fit"]) & set(idx["seen"]))
        g = pairs([rows[i] for i in idx["seen"]])
        self.assertEqual(
            [len(g[k]) for k in ["A", "B", "C", "D", "D_tie"]], [12, 12, 6, 12, 6]
        )

    def test_pipeline(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root)
            src = next((root / "data").glob("train-0*"))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                list(read_split([src], "train", 4, {}))
            with self.assertRaisesRegex(ValueError, "duplicate frame"):
                list(read_split([src, src], "train", 4, {}))
            cache = root / "cache.npz"
            out = root / "run"
            prepare(root, cache, 4, fixture=True)
            run(cache, out, [42], 1, "cpu")
            probe(out)
            self.assertTrue((out / "language.csv").is_file())
            self.assertEqual(route([""] * 5).tolist(), [0] * 5)
            with (out / "metrics.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(
                set(r["model"] for r in rows), {"E1", "E2", "E3", "E4", "E5", "QA"}
            )
            self.assertTrue(
                all(
                    float(r["value"]) == 1
                    for r in rows
                    if r["model"] == "E4" and r["metric"].endswith("_swap")
                )
            )
            self.assertTrue((out / "report.md").is_file())
