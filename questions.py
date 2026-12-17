"""Deterministic question routing, not an LLM evaluation."""

import json
from collections import defaultdict

import numpy as np

QUESTIONS = [
    ("哪次接触力度档位更高？", "哪边用力更大？"),
    ("哪次接触力度档位更低？", "哪边用力更小？"),
    ("哪边在旋转？", "哪一次做了转动？"),
    ("两次操作类型一样吗？", "动作是否相同？"),
    ("哪边按压深度更大？", "哪个压得更深？"),
]


def answers(rel, a, b):
    return [
        "B同A"[rel],
        "A同B"[rel],
        ("都不是", "B", "A", "都是")[2 * a + b],
        "是" if a == b else "否",
        "证据不足",
    ]


def qa(out, seed, records, meta, add):
    grouped = defaultdict(list)
    with (out / f"questions_{seed}.jsonl").open("w") as file:
        for r in records:
            a, b = r["a"], r["b"]
            gold = answers(r["true"], meta[a]["m"], meta[b]["m"])
            pred = answers(r["E5"], r["motion_a"], r["motion_b"])
            grouped[r["split"]].append([u == v for u, v in zip(gold, pred)])
            # Index in the question bank is the explicit operation code.
            print(
                json.dumps(
                    dict(
                        a=int(a),
                        b=int(b),
                        questions=QUESTIONS,
                        truth=gold,
                        prediction=pred,
                    ),
                    ensure_ascii=False,
                ),
                file=file,
            )
    for split, flags in grouped.items():
        flags = np.array(flags)
        for j, name in enumerate(["higher", "lower", "rotation", "same_motion"]):
            add(split, "ordered", "QA", name, flags[:, j].mean(), len(flags))
        add(
            split,
            "ordered",
            "QA",
            "all_correct",
            flags[:, :4].all(1).mean(),
            len(flags),
        )
