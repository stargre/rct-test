"""Paired comparisons with a material-node bootstrap, and text tests."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score

from .model import macro
from .protocol import NAMES, flip_mask, signs, targets


def average(a):
    return float(np.mean(a)) if len(a) else None


def metrics(y, p, delta, reg=None):
    flip = flip_mask(y)
    same = y[:, 0] * y[:, 1] == 1
    row = dict(
        macro_f1=macro(y, p),
        nonredundant_f1=macro(y[:, [0, 1, 3]], p[:, [0, 1, 3]]),
        accuracy=float((y == p).mean()),
        flip_n=int(flip.sum()),
        flip_both_correct=average((y[flip, :2] == p[flip, :2]).all(1)),
        stable_n=int(same.sum()),
        false_flip=average(flip_mask(p)[same]),
        both_depths=average((y[:, :2] == p[:, :2]).all(1)),
    )
    for k, name in enumerate(NAMES):
        row[name + "_f1"] = f1_score(
            y[:, k], p[:, k], labels=[-1, 0, 1], average="macro", zero_division=0
        )
        if reg is not None:
            row[name + "_MAE"] = float(np.abs(reg[:, k] - delta[:, k]).mean())
    return row


def baselines(x, meta, f, d, eps):
    res = {}
    train = (meta.split == "train").values
    val = (meta.split == "val").values
    for name, arr in [("curve", x.reshape(len(x), -1)), ("last_frame", x[:, -1])]:
        best = np.inf
        for alpha in (1.0, 100.0, 10000.0):
            net = Ridge(alpha=alpha).fit(arr[train], f[train])
            score = np.mean(np.abs(net.predict(arr[val]) - f[val]))
            if score < best:
                best = score
                pred = net.predict(arr)
                chosen = alpha
        t = targets(pred)
        delta = t[d.i] - t[d.j]
        res[name] = (signs(delta, eps), delta, chosen)
    return res


def boot(d, y, preds, n, seed):
    # Cache each unordered pair's confusion contributions. In a bootstrap sample,
    # a pair gets the product of its endpoint multiplicities, no self edges.
    if not n:
        return []
    mats = np.unique(d[["A", "B"]].values)
    a, b = np.searchsorted(mats, d.A), np.searchsorted(mats, d.B)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(mats), np.ones(len(mats)) / len(mats), size=n)
    w = weights[:, a] * weights[:, b]
    w = w[w.sum(1) > 0]
    if len(w) == 0:
        return []
    scores = {}
    for name in sorted(
        set(preds)
        & {
            "aligned",
            "physical",
            "no_condition",
            "curve",
            "coded",
            "permuted",
            "shuffled",
            "unseen_text",
        }
    ):
        p = preds[name]
        ids = np.arange(4) * 9 + (y + 1) * 3 + (p + 1)
        flat = np.eye(36, dtype=np.float32)[ids].sum(1)
        c = (w.astype("float32") @ flat).reshape(-1, 4, 3, 3)
        scores[name] = (
            2 * np.diagonal(c, axis1=2, axis2=3) / np.maximum(1, c.sum(2) + c.sum(3))
        ).mean((1, 2))
    rows = []
    for name, v in scores.items():
        if name == "aligned":
            continue
        diff = scores["aligned"] - v
        rows.append(
            dict(
                comparison="aligned minus " + name,
                estimate=macro(y, preds["aligned"]) - macro(y, preds[name]),
                low=float(np.quantile(diff, 0.025)),
                high=float(np.quantile(diff, 0.975)),
                valid_draws=len(diff),
            )
        )
    return rows


def text_test(y, answers, align, bank, d, out):
    # answers [pair, family, query]; align [pair, family, query, 12]
    stats = []
    for h in range(answers.shape[1]):
        pos = 3 * np.arange(4) + 1 + y
        ranked = np.argsort(-align[:, h], axis=-1)
        rank = (ranked == pos[..., None]).argmax(-1) + 1
        stats.append(
            dict(
                family=h,
                held_out=h >= 3,
                matched_3way=average(y == answers[:, h]),
                recall1=average(rank == 1),
                mrr=average(1 / rank),
            )
        )
    pd.DataFrame(stats).to_csv(out / "language.csv", index=False)
    case = d[["A", "B", "sensor", "position"]].copy()
    for k, q in enumerate(NAMES):
        case[q + "_gold"] = bank[3, k, 1 + y[:, k]]
        case[q + "_pred"] = bank[3, k, 1 + answers[:, 3, k]]
    case.to_csv(out / "statements.csv", index=False)
    return dict(
        both_unseen_correct=average((answers[:, 3:] == y[:, None, :]).all(axis=1)),
        unseen_agreement=average(answers[:, 3] == answers[:, 4]),
    )


def decisions(d, y, pred, out):
    """Two constraints. The answer can be A, B or neither. Ties fail strict criteria."""

    def solve(a):
        return np.where(
            (a[:, 1] < 0) & (a[:, 3] > 0),
            "A",
            np.where((a[:, 1] > 0) & (a[:, 3] < 0), "B", "neither"),
        )

    case = d[["A", "B", "sensor", "position"]].copy()
    case["truth"] = solve(y)
    scores = {}
    for k, p in pred.items():
        case[k] = solve(p)
        scores[k] = dict(
            accuracy=average(case.truth == case[k]),
            macro_f1=f1_score(
                case.truth,
                case[k],
                labels=["A", "B", "neither"],
                average="macro",
                zero_division=0,
            ),
        )
    case.to_csv(out / "decisions.csv", index=False)
    return scores
