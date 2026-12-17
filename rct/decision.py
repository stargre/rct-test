"""Evaluate a local frozen chat model on the same test rows with matched evidence."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score


def prompts(record, mode):
    name = "相对首帧的法向力增量" if mode == "increment" else "法向力读数"
    fields = [f"1.2毫米处的{name}", "0.8至1.2毫米区间的平均力增长率"]
    task = (
        "只输出 A、B 或 N 中的一个字母。选择同时满足两个要求的对象："
        f"{fields[0]}严格更小，并且{fields[1]}严格更大。"
        "接近不算满足严格不等；无解或信息不足时选 N。"
    )

    def info(prefix, table):
        sentences = []
        for q, key in zip(fields, ["F12", "K12"]):
            v = int(record[prefix + key if prefix else key + "_class"])
            op = (
                {1: ">", 0: "≈", -1: "<"}
                if table
                else {1: "大于", 0: "接近", -1: "小于"}
            )
            sentences.append(q + "：A" + op[v] + "B")
        return "。".join(sentences)

    return {
        "none": task,
        "curve": task + info("curve_", False),
        "symbols": task + info("aligned_", True),
        "words": task + info("aligned_", False),
        "text_branch": task + info("unseen_text_", False),
        "oracle": task + info("", False),
    }


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    a = argparse.ArgumentParser()
    a.add_argument("run", type=Path)
    a.add_argument(
        "model", type=Path, help="Local causal chat model with chat template"
    )
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    config = json.loads((args.run / "config.json").read_text())
    d = pd.read_csv(args.run / "predictions.csv")
    gold = pd.read_csv(args.run / "decisions.csv")
    if not d[["i", "j"]].notna().all().all() or not d[
        ["A", "B", "sensor", "position"]
    ].equals(gold[["A", "B", "sensor", "position"]]):
        raise ValueError("Mismatched run files")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, dtype="auto"
        )
        .to("cuda" if torch.cuda.is_available() else "cpu")
        .eval()
    )
    cache = {}

    def query(q):
        if q not in cache:
            ids = tok.apply_chat_template(
                [{"role": "user", "content": q}],
                add_generation_prompt=True,
                return_tensors="pt",
                enable_thinking=False,
            ).to(model.device)
            with torch.inference_mode():
                out = model.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=8,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
            raw = tok.decode(out[0, ids.size(1) :], skip_special_tokens=True).strip()
            cache[q] = raw if re.fullmatch("[ABN]", raw) else "invalid"
        return cache[q]

    rows = []
    order = d.sample(frac=1, random_state=13)
    for idx, row in order.iloc[: args.limit or None].iterrows():
        expected = gold.loc[idx, "truth"].replace("neither", "N")
        rows.append(
            {
                "index": idx,
                "target": expected,
                **{k: query(q) for k, q in prompts(row, config["mode"]).items()},
            }
        )
    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    df.to_csv(args.out / "answers.csv", index=False)
    scores = {
        k: dict(
            accuracy=float((df[k] == df.target).mean()),
            invalid=float((df[k] == "invalid").mean()),
            macro_f1=f1_score(
                df.target,
                df[k],
                labels=["A", "B", "N"],
                average="macro",
                zero_division=0,
            ),
        )
        for k in df.columns[2:]
    }
    result = dict(
        model=str(args.model),
        source=config["source"],
        n=len(df),
        unique_prompts=len(cache),
        scores=scores,
    )
    (args.out / "scores.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
