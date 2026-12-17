"""Matched descriptive distances and paired leave-one-object-out sensitivity."""

from collections import defaultdict
from itertools import combinations
import numpy as np


def response(meta, fit, x):
    # For every fit anchor, compare against repetitions at its own region
    # and other objects with identical task and target level.
    features = x[fit].mean(1).cpu().numpy()
    lookup = defaultdict(list)
    for j, i in enumerate(fit):
        r = meta[i]
        lookup[r["m"], r["y"]].append(j)
    rows = []
    for (motion, level), ids in lookup.items():
        for j in ids:
            r = meta[fit[j]]
            d = defaultdict(list)
            for k in ids:
                other = meta[fit[k]]
                if j == k or (
                    r["obj"] == other["obj"] and r["region"] != other["region"]
                ):
                    continue
                d[other["obj"]].append(float(np.linalg.norm(features[j] - features[k])))
            within = d.pop(r["obj"], [])
            if within and d:
                rows.append(
                    dict(
                        anchor=fit[j],
                        motion=motion,
                        level=level + 1,
                        within=np.mean(within),
                        between=np.mean([np.mean(v) for v in d.values()]),
                    )
                )
    return rows


def sensitivity(records, meta, score):
    groups = defaultdict(list)
    for r in records:
        groups[r["split"]].append(r)
    result = []
    for split, data in groups.items():
        left, right = [
            np.array([meta[r[key]]["obj"] for r in data]) for key in ("a", "b")
        ]
        labels, p4, p5 = [
            np.array([r[key] for r in data]) for key in ("true", "E4", "E5")
        ]
        objects = sorted(set(left))
        masks = [("drop:" + o, (left != o) & (right != o)) for o in objects]
        masks.extend(
            (
                a + " vs " + b,
                ((left == a) & (right == b)) | ((left == b) & (right == a)),
            )
            for a, b in combinations(objects, 2)
        )
        for label, mask in masks:
            if not mask.any():
                continue
            s4, s5 = [score(labels[mask], p[mask], 3) for p in (p4, p5)]
            result.append(
                dict(
                    split=split,
                    subset=label,
                    n=int(mask.sum()),
                    E4=s4,
                    E5=s5,
                    delta=s5 - s4,
                )
            )
    return result
