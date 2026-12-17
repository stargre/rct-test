"""Touch-Ex E1-E5. Indices in a pair always refer to one partition."""

import csv
import json
import random
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from prepare import SPLITS
from diagnostics import response, sensitivity


def partition(meta):
    buckets = defaultdict(list)
    parts = {k: [] for k in ["fit", "seen", *SPLITS[1:]]}
    for i, r in enumerate(meta):
        if r["split"] == "train":
            buckets[r["obj"], r["region"], r["m"], r["y"]].append(i)
        else:
            parts[r["split"]].append(i)
    rng = random.Random(2026)
    for b in buckets.values():
        if len(b) < 2:
            raise ValueError("Need repeated training interactions for seen holdout")
        rng.shuffle(b)
        parts["seen"].append(b[0])
        parts["fit"].extend(b[1:])
    flat = sum(parts.values(), [])
    if sorted(flat) != list(range(len(meta))):
        raise ValueError("Partition mismatch")
    return parts


def pairs(rows):
    a, b = np.triu_indices(len(rows), 1)
    obj, m, y, reg = [
        np.array([r[k] for r in rows]) for k in ("obj", "m", "y", "region")
    ]
    cross = obj[a] != obj[b]
    diff = m[a] != m[b]
    tie = y[a] == y[b]
    masks = {
        "A": ~cross & (reg[a] == reg[b]) & ~diff & ~tie,
        "B": cross & ~diff & ~tie,
        "C": cross & ~diff & tie,
        "D": cross & diff & ~tie,
        "D_tie": cross & diff & tie,
    }
    return {k: np.column_stack([a[v], b[v]]) for k, v in masks.items()}


def f1(y, p, n):
    cm = np.bincount(n * y + p, minlength=n * n).reshape(n, n)
    return float(np.mean(2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))))


class Encoder(nn.Module):
    def __init__(self, kind, d):
        super().__init__()
        self.kind = kind
        if kind == "E3":
            self.project = nn.Sequential(
                nn.Linear(2 * d, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.2)
            )
            self.gru = nn.GRU(96, 64, batch_first=True)
        self.head = nn.Linear(64 if kind == "E3" else d, 5)

    def forward(self, x):
        if self.kind == "E1":
            z = x[:, x.size(1) // 2]
        elif self.kind == "E2":
            z = x.mean(1)
        else:
            dx = x.diff(dim=1, prepend=x[:, :1])
            z = self.gru(self.project(torch.cat([x, dx], -1)))[0].mean(1)
        return z, self.head(z)


def train_encoder(kind, x, y, m, parts, epochs):
    model = Encoder(kind, x.size(2)).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    ce = nn.CrossEntropyLoss()
    best = -1
    train = torch.tensor(parts["fit"], device=x.device)
    v = parts[SPLITS[1]]
    for ep in range(epochs):
        model.train()
        for idx in train[torch.randperm(len(train), device=x.device)].split(64):
            pred = model(x[idx])[1]
            loss = ce(pred[:, :3], y[idx]) + ce(pred[:, 3:], m[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = model(x[v])[1].cpu().numpy()
            score = (
                f1(y[v].cpu().numpy(), p[:, :3].argmax(1), 3)
                + f1(m[v].cpu().numpy(), p[:, 3:].argmax(1), 2)
            ) / 2
        if score > best:
            best = score
            state = deepcopy(model.state_dict())
            epoch = ep + 1
    model.load_state_dict(state)
    return model, epoch


class Relation(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(256, 96), nn.GELU(), nn.Dropout(0.2), nn.Linear(96, 3)
        )

    def forward(self, u, v):
        return self.net(torch.cat([u, v, u - v, abs(u - v)], 1))


def oriented(p):
    return np.vstack((p, p[:, ::-1]))


def train_relation(z, y, groups, epochs):
    net = Relation().to(z.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    best = -1
    tr = groups["fit"]
    # Match the three relation classes in expectation, include same-object controls.
    pools = [
        torch.tensor(oriented(tr[k]), device=z.device)
        for k in ["A", "B", "C", "D", "D_tie"]
    ]
    val = groups[SPLITS[1]]
    a, b = oriented(np.vstack([val[k] for k in ["B", "C", "D", "D_tie"]])).T
    target = (y[a] - y[b]).sign() + 1
    for ep in range(epochs):
        net.train()
        for _ in range(24):
            i, j = torch.cat(
                [
                    pool[torch.randint(len(pool), (size,), device=z.device)]
                    for pool, size in zip(pools, [32, 112, 64, 112, 64])
                ]
            ).T
            loss = nn.functional.cross_entropy(
                net(z[i], z[j]), (y[i] - y[j]).sign() + 1
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = net(z[a], z[b]).argmax(1)
            score = f1(target.cpu().numpy(), p.cpu().numpy(), 3)
        if score > best:
            best = score
            state = deepcopy(net.state_dict())
            epoch = ep + 1
    net.load_state_dict(state)
    return net, epoch


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(split, idx, g, y, m, outputs, net, condition, add, records):
    Y, M = y[idx], m[idx]
    for k, (_, logits) in outputs.items():
        p = logits[idx].cpu().numpy()
        for task, t, h in [("force", Y, p[:, :3]), ("motion", M, p[:, 3:])]:
            pred = h.argmax(1)
            add(split, condition, k, task + "_f1", f1(t, pred, h.shape[1]), len(idx))
            add(split, condition, k, task + "_acc", np.mean(t == pred), len(idx))
    z, logits = outputs["E3"]
    fy = logits[:, :3].argmax(1).cpu().numpy()
    fm = logits[:, 3:].argmax(1).cpu().numpy()
    combined = defaultdict(list)
    for key, pair in g.items():
        i, j = oriented(pair).T
        target = np.sign(y[i] - y[j]) + 1
        direct = (
            torch.cat(
                [
                    net(z[a], z[b]).argmax(1)
                    for a, b in zip(
                        np.array_split(i, 1 + len(i) // 4096),
                        np.array_split(j, 1 + len(j) // 4096),
                    )
                ]
            )
            .cpu()
            .numpy()
        )
        pred4 = np.sign(fy[i] - fy[j]) + 1
        for name, pred in [("E4", pred4), ("E5", direct)]:
            add(split, condition, name, key + "_acc", np.mean(pred == target), len(i))
            add(
                split,
                condition,
                name,
                key + "_swap",
                np.mean(pred[: len(pair)] == 2 - pred[len(pair) :]),
                len(pair),
            )
            if key != "A":
                combined[name].append(np.stack((target, pred)))
        if key != "A" and condition == "ordered":
            for a, b, t, p, q in zip(i, j, target, pred4, direct):
                records.append(
                    dict(
                        split=split,
                        group=key,
                        a=a,
                        b=b,
                        true=t,
                        E4=p,
                        E5=q,
                        motion_same=int(m[a] == m[b]),
                        pred_same=int(fm[a] == fm[b]),
                        motion_a=int(fm[a]),
                        motion_b=int(fm[b]),
                    )
                )
    for name, values in combined.items():
        t, p = np.hstack(values)
        add(split, condition, name, "cross_f1", f1(t, p, 3), len(t))
        add(split, condition, name, "cross_acc", np.mean(t == p), len(t))
    i, j = np.vstack([g[k] for k in ["B", "C", "D", "D_tie"]]).T
    add(
        split,
        condition,
        "E3",
        "same_motion_acc",
        np.mean((fm[i] == fm[j]) == (m[i] == m[j])),
        len(i),
    )


def run(cache, out, seeds, epochs, device):
    with np.load(cache) as data:
        meta = json.loads(str(data["meta"]))
        raw = torch.tensor(data["x"], device=device)
        fixture = bool(data["fixture"])
    parts = partition(meta)
    groups = {}
    for k, idx in parts.items():
        g = pairs([meta[i] for i in idx])
        if any(len(v) == 0 for v in g.values()):
            raise ValueError(f"Empty pair group: {k}")
        groups[k] = {name: np.asarray(idx)[p] for name, p in g.items()}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "manifest.csv",
        [
            dict(index=i, partition=k, **meta[i])
            for k, idx in parts.items()
            for i in idx
        ],
    )
    mu = raw[parts["fit"]].mean((0, 1))
    sd = raw[parts["fit"]].std((0, 1)).clamp_min(0.001)
    x = ((raw - mu) / sd).clamp(-8, 8)
    distances = response(meta, parts["fit"], x)
    if distances:
        write(out / "response.csv", distances)
    y, m = [torch.tensor([r[key] for r in meta], device=device) for key in ["y", "m"]]
    (out / "config.json").write_text(
        json.dumps(
            dict(
                seeds=seeds,
                epochs=epochs,
                device=str(device),
                frames=x.size(1),
                fixture=fixture,
                torch=str(torch.__version__),
                numpy=np.__version__,
                counts={k: len(v) for k, v in parts.items()},
            ),
            indent=2,
        )
    )
    rows = []

    def add(split, condition, model, metric, value, n):
        rows.append(
            dict(
                seed=seed,
                split=split,
                condition=condition,
                model=model,
                metric=metric,
                value=float(value),
                n=n,
            )
        )

    for seed in seeds:
        torch.manual_seed(seed)
        models = {}
        selected = {}
        records = []
        for kind in ["E1", "E2", "E3"]:
            models[kind], selected[kind] = train_encoder(kind, x, y, m, parts, epochs)
        with torch.no_grad():
            z = models["E3"](x)[0]
        net, selected["E5"] = train_relation(z, y, groups, epochs)
        print("seed", seed, "selected epochs", selected, flush=True)
        torch.save(
            dict(
                mean=mu,
                std=sd,
                selected=selected,
                **{k: v.state_dict() for k, v in models.items()},
                E5=net.state_dict(),
            ),
            out / f"model_{seed}.pt",
        )
        gen = torch.Generator().manual_seed(777)
        perm = torch.rand(x.shape[:2], generator=gen).argsort(1).to(device)
        with torch.no_grad():
            for condition, inputs in [
                ("ordered", x),
                ("shuffled", x.gather(1, perm[:, :, None].expand_as(x))),
            ]:
                outputs = {k: model(inputs) for k, model in models.items()}
                for split, idx in parts.items():
                    if split != "fit":
                        evaluate(
                            split,
                            idx,
                            groups[split],
                            y.cpu().numpy(),
                            m.cpu().numpy(),
                            outputs,
                            net,
                            condition,
                            add,
                            records,
                        )
        write(out / f"pairs_{seed}.csv", records)
        write(out / f"sensitivity_{seed}.csv", sensitivity(records, meta, f1))
        from questions import qa

        qa(out, seed, records, meta, add)
        write(out / "metrics.csv", rows)
    summarize(rows, out, fixture)


def summarize(rows, out, fixture):
    table = defaultdict(dict)
    for r in rows:
        table[r["split"], r["condition"], r["model"], r["metric"]][r["seed"]] = r[
            "value"
        ]
    for (s, c, k, t), values in list(table.items()):

        def diff(other, label):
            table[s, c, k, label] = {i: v - other[i] for i, v in values.items()}

        if k == "E5" and t in ("cross_f1", "cross_acc", "B_acc", "C_acc", "D_acc"):
            diff(table[s, c, "E4", t], "gain_over_E4_" + t)
        if c == "ordered" and (s, "shuffled", k, t) in table:
            diff(table[s, "shuffled", k, t], "order_gain_" + t)
        if s.startswith("test_") and ("seen", c, k, t) in table:
            diff(table["seen", c, k, t], "seen_minus_test_" + t)
    summary = []
    for (s, c, k, t), vals in sorted(table.items()):
        a = list(vals.values())
        summary.append(
            dict(
                split=s,
                condition=c,
                model=k,
                metric=t,
                mean=np.mean(a),
                std=np.std(a, ddof=1) if len(a) > 1 else "",
                seeds=len(a),
            )
        )
    write(out / "summary.csv", summary)
    lines = [
        "# " + ("Synthetic smoke test" if fixture else "Touch-Ex"),
        "",
        "|Split|Model|Metric|Mean|Seed SD|",
        "|---|---|---|---:|---:|",
    ]
    for r in summary:
        if r["condition"] == "ordered" and r["metric"] in (
            "motion_f1",
            "force_f1",
            "cross_f1",
            "gain_over_E4_cross_f1",
            "order_gain_motion_f1",
            "all_correct",
            "same_motion_acc",
            "B_acc",
            "C_acc",
            "D_acc",
        ):
            sd = r["std"]
            lines.append(
                f"|{r['split']}|{r['model']}|{r['metric']}|{r['mean']:.4f}|{sd if sd == '' else round(sd, 4)}|"
            )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(out / "report.md")
