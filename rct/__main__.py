import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .evaluate import baselines, boot, decisions, metrics, text_test
from .ingest import KEY, audit, build, infer_columns, inspect, manifest, verify_demo
from .model import fit, predict, sentences, text_features
from .protocol import (
    NAMES,
    features,
    grid_data,
    holdout_permutation,
    pairs,
    sensitivity,
    signs,
)


def arguments():
    a = argparse.ArgumentParser(
        description="RCT relation pipeline. See README.md for a complete run."
    )
    sp = a.add_subparsers(dest="command", required=True)
    for name in ("inspect", "index", "audit", "analyze", "run"):
        p = sp.add_parser(name)
        p.add_argument("root", type=Path)
        if name == "inspect":
            continue
        p.add_argument("--csv", type=Path, help="manifest; default ROOT/frames.csv")
        if name == "index":
            p.add_argument("--z-col", type=int)
            p.add_argument("--fz-col", type=int)
            p.add_argument("--reference", type=Path)
            continue
        p.add_argument("--out", type=Path, required=True)
        if name == "audit":
            p.add_argument("--images", action="store_true")
            continue
        p.add_argument("--mode", choices=["raw", "increment"], default="increment")
        p.add_argument(
            "--sensor", help="string ID e.g. 1, default all (matched within sensor)"
        )
        p.add_argument("--eps-f", type=float, default=0.25)
        p.add_argument("--eps-k", type=float, default=0.5)
        p.add_argument("--split-seed", type=int, default=42)
        p.add_argument(
            "--cap",
            type=int,
            default=0,
            help="training comparisons per sensor/site, 0=all",
        )
        if name == "analyze":
            continue
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--batch", type=int, default=256)
        p.add_argument("--epochs", type=int, default=20)
        p.add_argument("--bootstrap", type=int, default=500)
        p.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
        p.add_argument(
            "--dino", help="optional local DINOv2 model folder or HF identifier"
        )
        p.add_argument("--text-encoder", help="optional sentence-transformers model")
        p.add_argument(
            "--smoke",
            action="store_true",
            help="synthetic only; never use for reported RCT results",
        )
    return a.parse_args()


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, default=str, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf8",
    )


def experiment(args, df, path):
    out = args.out
    source = (
        (args.root / "SOURCE").read_text().strip()
        if (args.root / "SOURCE").exists()
        else "external (verify provenance)"
    )
    if df.material.str.startswith("syn").all():
        source = "synthetic"
    if args.command == "run" and (source == "synthetic") != args.smoke:
        raise ValueError(
            "Synthetic runs require --smoke. Do not use --smoke with real data."
        )
    if (
        min(args.eps_f, args.eps_k) <= 0
        or not np.isfinite([args.eps_f, args.eps_k]).all()
        or args.cap < 0
    ):
        raise ValueError("Thresholds must be finite positive, cap nonnegative")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty. Choose a NEW output directory.")
    out.mkdir(parents=True, exist_ok=True)
    config = dict(
        vars(args),
        source=source,
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    write_json(out / "config.json", config)
    meta, ims, f = grid_data(df, args.mode, args.split_seed, out, args.sensor)
    d, delta = pairs(meta, f, args.split_seed, args.cap)
    eps = np.array([args.eps_f] * 2 + [args.eps_k] * 2)
    y = signs(delta, eps)
    print("Materials by split:", meta.groupby("split").material.nunique().to_dict())
    print(
        "Usable sequences:",
        len(meta),
        "of",
        len(df.groupby(KEY)),
        "pairs:",
        d.split.value_counts().to_dict(),
    )
    sensitivity(d, delta, eps, out)
    # Hold pair membership fixed when checking the choice of baseline.
    first = df[df.depth_mm == 0].set_index(KEY).force_n
    start = first.loc[pd.MultiIndex.from_frame(meta[KEY])].to_numpy()[:, None]
    raw_f = f if args.mode == "raw" else f + start
    base_rows = []
    for baseline, offset in [
        ("raw", 0.0),
        ("first", raw_f[:, 0:1]),
        ("early_median", np.median(raw_f[:, :3], axis=1, keepdims=True)),
    ]:
        data = raw_f - offset
        diff = data[d.i][:, [4, 12]] - data[d.j][:, [4, 12]]
        rel = signs(diff, eps[:2])
        for sp, g in d.groupby("split"):
            z = rel[g.index]
            direction = z[:, 0] * z[:, 1]
            base_rows.append(
                dict(
                    split=sp,
                    baseline=baseline,
                    directional=int((direction != 0).sum()),
                    flips=int((direction == -1).sum()),
                    rows=len(z),
                )
            )
    pd.DataFrame(base_rows).to_csv(out / "offset_sensitivity.csv", index=False)
    raw = d.copy()
    for k, name in enumerate(NAMES):
        raw[name + "_diff"] = delta[:, k]
        raw[name + "_class"] = y[:, k]
    raw.to_csv(out / "pairs.csv", index=False)
    bank = sentences(args.mode)
    write_json(out / "prompts.json", bank.tolist())
    strata = []
    for name, g in d.groupby("split"):
        for k, q in enumerate(NAMES):
            strata.append([name, q, *np.bincount(1 + y[g.index, k], minlength=3)])
    pd.DataFrame(strata, columns=["split", "task", "less", "near", "greater"]).to_csv(
        out / "support.csv", index=False
    )
    if args.command == "analyze":
        return
    if min(args.epochs, args.batch) < 1 or args.bootstrap < 0:
        raise ValueError("Invalid training arguments")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    x, mean, scale = features(ims, args.root, meta, device, args.dino)
    np.savez(out / "normalization.npz", mean=mean, scale=scale)
    mask = (d.split == "test").to_numpy()
    test = d[mask].reset_index(drop=True)
    truth = y[mask]
    numeric = delta[mask]
    predictions = {}
    table = {}
    detail = raw.loc[mask].copy()

    def record(name, p, reg=None):
        predictions[name] = p
        table[name] = metrics(truth, p, numeric, reg)
        for k, q in enumerate(NAMES):
            detail[name + "_" + q] = p[:, k]
            if reg is not None:
                detail[name + "_" + q + "_delta"] = reg[:, k]

    majority = np.array(
        [np.bincount(c + 1, minlength=3).argmax() - 1 for c in y[d.split == "train"].T]
    )
    record("condition_only", np.broadcast_to(majority, truth.shape))
    for name, (p, r, alpha) in baselines(x, meta, f, test, eps).items():
        record(name, p, r)
        table[name]["ridge_alpha"] = alpha
    txt = text_features(bank, args.text_encoder, device)
    x = torch.tensor(x, dtype=torch.float32, device=device)
    for variant in ["physical", "no_condition", "coded", "permuted", "aligned"]:
        training_bank = txt
        if variant == "permuted":
            # Same set of sentence vectors and projection size. Break the semantics,
            # preserving the arbitrary mapping across training templates.
            rng = np.random.default_rng(args.seed)
            order = rng.permutation(12)
            while np.any(order == np.arange(12)):
                order = rng.permutation(12)
            write_json(out / "permutation.json", order.tolist())
            training_bank = txt.flatten(1, 2)[:, order].reshape_as(txt)
        if variant == "coded":
            training_bank = torch.zeros_like(txt)
            training_bank.view(len(txt), 12, -1)[:, :, :12] = torch.eye(
                12, device=device
            )
        net, hist, sc = fit(
            x,
            d,
            delta,
            eps,
            training_bank,
            args.seed,
            args.epochs,
            args.batch,
            variant,
            out,
        )
        pd.DataFrame(hist).to_csv(out / (variant + "_history.csv"), index=False)
        p, r, a, al = predict(net, x, test, txt, sc, variant == "no_condition")
        record(variant, p, r)
        print(variant, "test physical macro-F1", round(table[variant]["macro_f1"], 4))
        if variant == "aligned":
            record("unseen_text", a[:, 3])
            record("unseen_text_reverse", a[:, 4])
            checks = text_test(truth, a, al, bank, test, out)
            perm = holdout_permutation(meta, args.seed)
            record("shuffled", *predict(net, x[perm], test, txt, sc)[:2])
            record("no_image", *predict(net, torch.zeros_like(x), test, txt, sc)[:2])
            rev = test.assign(i=test.j, j=test.i)
            inv = predict(net, x, rev, txt, sc)
            checks["swap_consistency"] = float(np.mean(inv[0] == -p))
            checks["text_swap_consistency"] = float(np.mean(inv[2][:, 3] == -a[:, 3]))
            write_json(out / "checks.json", checks)
    write_json(out / "selection.json", decisions(test, truth, predictions, out))
    detail.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(table).T.to_csv(out / "metrics.csv", index_label="model")
    ci = boot(test, truth, predictions, args.bootstrap, args.seed)
    write_json(out / "paired_bootstrap.json", ci)
    distribution = pd.read_csv(out / "sensitivity.csv")
    s = distribution[
        (distribution.split == "test") & (distribution.tolerance_factor == 1)
    ].iloc[0]
    report = [
        f"# RCT 关系实验 · {source}",
        "",
        "合成联调，禁止作为科学证据。"
        if source == "synthetic"
        else "外部数据，请核对来源、标定与样本支持度。",
        f"模式 {args.mode}，测试材料 {meta[meta.split == 'test'].material.nunique()}，物体对 {int(s.unique_pairs)}，匹配记录对 {int(s.rows)}。",
        f"有方向的记录对 {int(s.directional)}，其中发生方向反转 {int(s.flips)}。跨可用上下文一致反转的材料对 {int(s.consistent_across_available_contexts)}。位置和传感器不是独立重复。",
        "",
        "|模型|方向宏 F1|反转双正确率|不反转误翻率|",
        "|---|---:|---:|---:|",
    ]

    def fmt(v):
        return "NA" if v is None else f"{v:.3f}"

    for name, row in table.items():
        report.append(
            "|"
            + name
            + "|"
            + "|".join(
                fmt(row[k]) for k in ["macro_f1", "flip_both_correct", "false_flip"]
            )
            + "|"
        )
    report += ["", "## 材料节点重采样，宏 F1 配对差值", ""]
    for c in ci:
        report.append(
            f"- {c['comparison']}  {c['estimate']:.3f}  [ {c['low']:.3f}, {c['high']:.3f} ]"
        )
    report += [
        "",
        "主比较 aligned 与 physical 共用物理头结构。unseen_text 是三候选句匹配，请另读 language.csv。固定三类宏 F1 的缺失类按 0 计，查 support.csv。NA 表示没有适用样本。单次划分不证明因果或跨材料普适性。",
    ]
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf8")
    print("Done:", out / "report.md")


def main():
    args = arguments()
    root = args.root
    if args.command == "inspect":
        return inspect(root)
    path = args.csv or root / "frames.csv"
    if args.command == "index":
        if path.exists():
            raise FileExistsError(f"{path} exists. Use --csv NEWFILE.")
        if args.reference and args.z_col is None and args.fz_col is None:
            args.z_col, args.fz_col = infer_columns(root, args.reference)
        df = build(root, args.z_col, args.fz_col)
        if args.reference:
            verify_demo(df, args.reference)
        path.parent.mkdir(exist_ok=True, parents=True)
        df.to_csv(path, index=False)
        print("Indexed", len(df), "frames:", path)
        return
    df = manifest(path)
    if args.command == "audit":
        return audit(df, root, args.out, args.images)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        experiment(args, df, path)


if __name__ == "__main__":
    main()
