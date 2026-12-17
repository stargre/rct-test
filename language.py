"""Separate lexical intent probe. Reads predictions only, no tactile retraining."""

import csv, json, sys
from pathlib import Path
import numpy as np
from questions import QUESTIONS
from bench import write

TRAIN = [
    ["哪边接触力度更大", "哪边力度档位更高", "哪个用力更重"],
    ["哪边接触力度更小", "哪边力度档位更低", "哪个用力更轻"],
    ["哪个在旋转", "哪边做了旋转动作", "哪次在转动"],
    ["动作类型相同吗", "两边动作一样吗", "操作是否一致"],
    ["哪次压入更深", "哪个按压深度大", "哪边深度更大"],
]
HELD = [
    "比较两次接触，哪次力度较高？",
    "哪次的施力较轻？",
    "哪一侧有转动动作？",
    "两段的操作是否相同？",
    "哪个物体被压得较深？",
]


def route(prompts):
    texts = sum(TRAIN, [])
    vocab = sorted(set("".join(texts)))

    def vector(t):
        return np.array([[s.count(c) for c in vocab] for s in t], dtype=float)

    x = vector(texts)
    w = np.linalg.solve(
        x.T @ x + np.eye(len(vocab)), x.T @ np.repeat(np.eye(5), 3, axis=0)
    )
    return (vector(prompts) @ w).argmax(1)


def probe(folder):
    folder = Path(folder)
    seeds = json.loads((folder / "config.json").read_text())["seeds"]
    routes = {
        "canonical": route([q[0] for q in QUESTIONS]),
        "paraphrase": route([q[1] for q in QUESTIONS]),
        "held": route(HELD),
        "no_question": route([""] * 5),
        "wrong_question": np.roll(route(HELD), 1),
    }
    rows = []
    for seed in seeds:
        grouped = {}
        with (
            (folder / f"questions_{seed}.jsonl").open() as stream,
            (folder / "manifest.csv").open() as file,
        ):
            labels = {int(r["index"]): r["partition"] for r in csv.DictReader(file)}
            for line in stream:
                r = json.loads(line)
                grouped.setdefault(labels[r["a"]], []).append(
                    (r["truth"], r["prediction"])
                )
        for split, items in grouped.items():
            y, p = np.asarray(items).transpose(1, 0, 2)
            for name, idx in routes.items():
                ans = p[:, idx]
                ok = ans == y
                rows.append(
                    dict(
                        seed=seed,
                        split=split,
                        condition=name,
                        route="".join(map(str, idx)),
                        intent_acc=np.mean(idx == np.arange(5)),
                        answer_acc=ok[:, :4].mean(),
                        joint=ok[:, :4].all(1).mean(),
                        depth_abstain=ok[:, 4].mean(),
                        agreement=(
                            ans[:, :4] == p[:, routes["canonical"]][:, :4]
                        ).mean(),
                    )
                )
    write(folder / "language.csv", rows)


if __name__ == "__main__":
    probe(sys.argv[1])
