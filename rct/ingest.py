"""Strict manifest builder. Never infer forces from image order or filenames."""

import json
import re

import numpy as np
import pandas as pd

KEY = ["material", "sensor", "position"]
FIELDS = KEY + ["depth_mm", "force_n", "image"]
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?"


def checked(df):
    if missing := set(FIELDS) - set(df):
        raise ValueError(f"Missing {missing}. See README manifest schema.")
    df = df[FIELDS].copy()
    if df.empty or df.isna().any().any():
        raise ValueError("Empty or missing manifest entries")
    for k in KEY + ["image"]:
        df[k] = df[k].astype(str).str.strip()
        if df[k].eq("").any():
            raise ValueError(f"Empty {k}")
    for k in ["depth_mm", "force_n"]:
        df[k] = pd.to_numeric(df[k], errors="raise")
        if not np.isfinite(df[k]).all():
            raise ValueError(f"Invalid {k}")
    df.depth_mm = df.depth_mm.round(5)
    if (df.depth_mm < 0).any():
        raise ValueError(
            "Use increasing displacement from first contact, not absolute z"
        )
    if df.duplicated(KEY + ["depth_mm"]).any() or df.image.duplicated().any():
        raise ValueError(
            "Duplicate frame/depth. Separate repeated trials with unique position IDs."
        )
    return df.sort_values(KEY + ["depth_mm"]).reset_index(drop=True)


def manifest(path):
    return checked(pd.read_csv(path, dtype=str, keep_default_na=False))


def numeric_table(path):
    """Parse named or numeric rows. Column numbers refer only to numeric tokens."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    numeric = []
    header = None
    for line in lines:
        names = [
            re.sub(r"\(.*?\)|\[.*?\]", "", w.lower()).strip(" _")
            for w in re.split(r"[,;\s|]+", line.strip(" #\t"))
        ]
        if any(w in ("fz", "f_z", "force_z", "fz_n", "force_z_n") for w in names):
            if not re.search(r"[:=]\s*[-+\d]", line):
                header = names
                continue
        if line.strip().startswith("#"):
            continue
        parts = re.findall(NUM, line)
        if len(parts) >= 2:
            numeric.append([float(v) for v in parts])
    if not numeric or len(set(map(len, numeric))) != 1:
        raise ValueError(
            f"Nonrectangular force log {path}. Inspect a raw log or provide frames.csv."
        )
    arr = np.array(numeric)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite log {path}")
    return arr, header


def read_log(path, heights, z_col=None, fz_col=None):
    arr, header = numeric_table(path)
    if header and len(header) == arr.shape[1]:
        if fz_col is None:
            fz_col = next(
                i
                for i, w in enumerate(header)
                if w in ("fz", "f_z", "force_z", "fz_n", "force_z_n")
            )
        if z_col is None:
            z_col = next(
                (
                    i
                    for i, w in enumerate(header)
                    if w
                    in (
                        "z",
                        "depth",
                        "z_mm",
                        "depth_mm",
                        "height",
                        "height_mm",
                        "position_z",
                    )
                ),
                None,
            )
    target = np.asarray(heights, float)
    if z_col is None:
        options = [
            i
            for i, col in enumerate(arr.T)
            if all(np.isclose(col, z, rtol=0, atol=1e-4).sum() == 1 for z in target)
        ]
        if len(options) != 1:
            raise ValueError(
                f"Ambiguous robot height column {options} for {path}. Use --z-col."
            )
        z_col = options[0]
    if fz_col is None and arr.shape[1] == 2:
        fz_col = 1 - z_col
    if (
        fz_col is None
        or z_col == fz_col
        or not (0 <= fz_col < arr.shape[1] and 0 <= z_col < arr.shape[1])
    ):
        raise ValueError(
            f"Inspect {path} ({arr.shape[1]} numeric columns), specify --fz-col and --z-col (0-based)"
        )
    result = []
    for z in target:
        sel = np.isclose(arr[:, z_col], z, atol=1e-4, rtol=0)
        if sel.sum() != 1:
            raise ValueError(f"Missing/duplicate height {z} in {path}")
        result.append(abs(arr[sel, fz_col].item()))
    return result


def scan(root):
    return sorted(
        p
        for p in root.rglob("contact_frames")
        if p.is_dir()
        and p.parent.name.startswith("sensor_")
        and p.parents[2].name == "tactile_data"
    )


def build(root, z_col=None, fz_col=None):
    rows = []
    for folder in scan(root):
        mat = folder.parents[3]
        s = folder.parent.name.split("_")[-1]
        p = folder.parents[1].name.split("_")[-1]
        imgs = sorted(
            [(float(im.stem[6:]), im) for im in folder.glob("depth_*.png")],
            reverse=True,
        )
        if not imgs:
            raise ValueError(f"No depth_*.png under {folder}")
        log = mat / "force_data" / f"position_{p}_sensor_{s}.txt"
        forces = read_log(log, [z for z, _ in imgs], z_col, fz_col)
        for (z, im), force in zip(imgs, forces, strict=True):
            rows.append(
                [
                    mat.name.removeprefix("material_"),
                    s,
                    p,
                    imgs[0][0] - z,
                    force,
                    im.relative_to(root).as_posix(),
                ]
            )
    if not rows:
        raise ValueError(
            "No RCT contact_frames folders. Extract the archive or supply frames.csv."
        )
    return checked(pd.DataFrame(rows, columns=FIELDS))


def inspect(root):
    folders = scan(root)
    print("contact_frames directories:", len(folders))
    for path in sorted(root.rglob("*.csv"))[:6]:
        with path.open(errors="replace") as fh:
            print(path, fh.readline()[:240])
    logs = sorted(root.rglob("position_*_sensor_*.txt"))
    if folders:
        print("Example image:", next(folders[0].glob("depth_*.png"), None))
    if logs:
        print("Example log:", logs[0])
        for line in logs[0].read_text(errors="replace").splitlines()[:5]:
            print(line[:250], dict(enumerate(re.findall(NUM, line))))
    print("force logs:", len(logs))


def verify_demo(df, reference):
    ref = manifest(reference)
    keys = KEY + ["depth_mm"]
    d = df.copy()
    for t in (ref, d):
        t["material"] = t.material.str.removeprefix("material_").str.lstrip("0")
    joined = ref.merge(d, on=keys, suffixes=("_web", "_raw"), validate="one_to_one")
    if len(joined) != len(ref):
        raise ValueError(f"Only {len(joined)}/{len(ref)} demo rows match")
    err = abs(joined.force_n_raw - joined.force_n_web).max()
    print(f"Official web reference: {len(joined)} frames, max error {err:.5f} N")
    if err > 0.011:
        raise ValueError(
            "Raw values differ from web example. Check force column, signs, units and data version."
        )


def audit(df, root, out, check_images=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    if check_images:
        seen = set()
        for rel in df.image:
            path = (root / rel).resolve()
            if path in seen or not path.is_relative_to(root.resolve()):
                raise ValueError(f"Unsafe or reused image: {path}")
            seen.add(path)
            with Image.open(path) as im:
                im.load()
    series = []
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, (key, g) in enumerate(df.groupby(KEY)):
        x = g.depth_mm.to_numpy()
        f = g.force_n.to_numpy()
        series.append(
            [
                *key,
                len(g),
                x[0],
                x[-1],
                f[0],
                f[-1],
                float((np.diff(f) < 0).mean()) if len(g) > 1 else None,
                bool(len(g) > 1 and np.allclose(np.diff(x), 0.1)),
            ]
        )
        if i < 40:
            ax[0].plot(x, f, alpha=0.55)
            ax[1].plot(x, f - f[0], alpha=0.55)
    for a, title in zip(ax, ["Raw |Fz| (N)", "Change from first frame (N)"]):
        a.set(xlabel="Travel from first contact frame (mm)", ylabel=title)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=145)
    plt.close(fig)
    q = pd.DataFrame(
        series,
        columns=KEY
        + [
            "frames",
            "start_mm",
            "end_mm",
            "first_n",
            "last_n",
            "decrease_rate",
            "regular_grid",
        ],
    )
    q.to_csv(out / "sequences.csv", index=False)
    stats = dict(
        downward_steps=int(df.groupby(KEY).force_n.diff().lt(0).sum()),
        total_steps=len(df) - len(q),
        final_below_initial=int((q.last_n < q.first_n).sum()),
        materials=int(df.material.nunique()),
        sensors=sorted(df.sensor.unique()),
        frames=len(df),
        sequences=len(q),
        irregular_grid=int((~q.regular_grid).sum()),
        first_force_range_N=[q.first_n.min().item(), q.first_n.max().item()],
        images_verified=check_images,
    )
    (out / "audit.json").write_text(json.dumps(stats, indent=2))
    print(stats)


def infer_columns(root, ref):
    """Accept a column mapping only if it reproduces all published demo values."""
    candidates = None
    dirs = [
        folder
        for folder in root.rglob("material_*")
        if folder.name[9:].lstrip("0") == "701420" and folder.is_dir()
    ]
    if len(dirs) != 1:
        raise ValueError(
            "Need one material_0701420 folder for --reference. See README."
        )
    for (_, s, p), g in manifest(ref).groupby(KEY):
        folder = dirs[0]
        images = (
            folder / "tactile_data" / f"position_{p}" / f"sensor_{s}" / "contact_frames"
        )
        zs = sorted(
            [float(i.stem[6:]) for i in images.glob("depth_*.png")], reverse=True
        )
        if len(zs) != len(g):
            raise ValueError(f"Reference frame count mismatch {images}")
        log = folder / "force_data" / f"position_{p}_sensor_{s}.txt"
        arr, _ = numeric_table(log)
        found = set()
        for col, z in enumerate(arr.T):
            match = np.isclose(np.array(zs)[:, None], z, rtol=0, atol=1.0e-4)
            if not (match.sum(1) == 1).all():
                continue
            for k, v in enumerate(arr[match.argmax(1)].T):
                if (
                    col != k
                    and np.max(np.abs(np.abs(v) - g.force_n.to_numpy())) <= 0.011
                ):
                    found.add((col, k))
        candidates = found if candidates is None else candidates & found
        if not candidates:
            raise ValueError(
                f"No unambiguous z and force match for {log}. Inspect the source log."
            )
    if len(candidates) != 1:
        raise ValueError(f"Column match ambiguous: {candidates}")
    print("Reference-validated columns (z, Fz)", candidates)
    return candidates.pop()
