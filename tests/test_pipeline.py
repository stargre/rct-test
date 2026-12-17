import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rct.decision import prompts
from rct.evaluate import boot, metrics
from rct.ingest import FIELDS, build, checked, infer_columns, read_log, verify_demo
from rct.model import Compare, sentences, text_features
from rct.protocol import (
    flip_mask,
    grid_data,
    holdout_permutation,
    pairs,
    signs,
    targets,
)


class TestDataset(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.root = Path(temp.name)
        self.addCleanup(temp.cleanup)

    def test_mapping(self):
        mat = self.root / "material_0701420"
        contact = mat / "tactile_data/position_1/sensor_3/contact_frames"
        contact.mkdir(parents=True)
        (mat / "force_data").mkdir()
        for z in (108.4, 108.5):
            (contact / f"depth_{z}.png").touch()
        path = mat / "force_data/position_1_sensor_3.txt"
        path.write_text("2 108.4 13 -4\n1 108.5 18 -3\n")
        ref = self.root / "ref.csv"
        ref.write_text(
            "material,sensor,position,depth_mm,force_n,image\n0701420,3,1,0,3,a\n0701420,3,1,0.1,4,b\n"
        )
        self.assertEqual(infer_columns(self.root, ref), (1, 3))
        df = build(self.root, 1, 3)
        self.assertEqual(df.depth_mm.tolist(), [0.0, 0.1])
        self.assertEqual(df.force_n.tolist(), [3.0, 4.0])
        verify_demo(df, ref)
        with self.assertRaises(ValueError):
            verify_demo(build(self.root, 1, 2), ref)

    def test_reject_bad_logs(self):
        p = self.root / "d.txt"
        p.write_text("1,3,4\n2,4,5")
        with self.assertRaises(ValueError):
            read_log(p, [1, 2])
        p.write_text("z fx fz\n1 3 -5\n2 3 -6")
        self.assertEqual(read_log(p, [2, 1]), [6.0, 5.0])
        p.write_text("1 2\n1 3")
        with self.assertRaises(ValueError):
            read_log(p, [1], 0, 1)

    def test_leakage(self):
        frame = pd.DataFrame(
            [
                [str(m), "1", str(p), z / 10, z * m, f"{m}/{p}/{z}"]
                for m in range(15)
                for p in range(2)
                for z in range(13)
            ],
            columns=FIELDS,
        )
        with self.assertRaises(ValueError):
            checked(pd.concat([frame, frame]))
        meta, images, f = grid_data(checked(frame), "increment", 42, self.root)
        d, y = pairs(meta, f, 11)
        self.assertEqual(meta.groupby("material").split.nunique().max(), 1)
        for k in ["split", "position", "sensor"]:
            self.assertTrue((meta[k].values[d.i] == meta[k].values[d.j]).all())
        self.assertTrue((d.A != d.B).all())
        perm = holdout_permutation(meta, 42)
        self.assertTrue((meta.split.values == meta.split.values[perm]).all())
        self.assertTrue((meta.material.values != meta.material.values[perm]).all())
        frame.force_n += 172
        _, ims2, f2 = grid_data(checked(frame), "increment", 42, self.root)
        np.testing.assert_array_equal(images, ims2)
        np.testing.assert_allclose(f, f2)

    def test_flip(self):
        a = np.zeros((2, 13))
        a[:, 4] = [0.4, 0.6]
        a[:, 8] = [0.9, 1.2]
        a[:, 12] = [2.3, 1.8]
        t = targets(a)
        np.testing.assert_allclose(t[:, 3], [3.5, 1.5])
        lab = signs(t[0:1] - t[1:2], 0.1)
        self.assertTrue(flip_mask(lab)[0])
        self.assertEqual(metrics(lab, lab, None)["flip_both_correct"], 1.0)
        self.assertIsNone(metrics(lab, lab, None)["false_flip"])
        np.testing.assert_array_equal(signs(np.array([0.1, 0, -0.1]), 0.1), 0)

    def test_paired_bootstrap(self):
        d = pd.DataFrame({"A": ["a", "a", "b"], "B": ["b", "c", "c"]})
        y = np.array([[0, 1, 1, -1], [1, -1, -1, 0], [-1, 0, 0, 1]])
        row = boot(d, y, {"aligned": y, "physical": y}, 200, 42)[0]
        self.assertEqual((row["low"], row["high"]), (0, 0))

    def test_swap_and_condition(self):
        torch.manual_seed(3)
        x = torch.rand(3, 13, 12)
        bank = text_features(sentences("increment"), None, "cpu")
        net = Compare(12, bank.shape[-1]).eval()
        i, j = torch.tensor([0, 1]), torch.tensor([1, 2])
        logits, d, a = net(x, i, j, bank)
        r, v, _ = net(x, j, i, bank)
        torch.testing.assert_close(d, -v)
        torch.testing.assert_close(logits, r.flip(2))
        b = net(x, i, j, bank, True)[0]
        torch.testing.assert_close(b[:, 0], b[:, 1])
        self.assertEqual(tuple(a.shape), (2, 5, 4, 12))

    def test_decision_isolation(self):
        row = {
            k + q: 1
            for k in ("curve_", "aligned_", "unseen_text_")
            for q in ("F12", "K12")
        }
        row.update(F12_class=1, K12_class=1)
        a = prompts(row, "increment")
        row["F12_class"] = -1
        b = prompts(row, "increment")
        self.assertEqual([k for k in a if a[k] != b[k]], ["oracle"])


if __name__ == "__main__":
    unittest.main()
