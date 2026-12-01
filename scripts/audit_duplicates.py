"""Audit an image dataset for duplicates, train/test leakage and label conflicts.

Runs on the dataset AS DISTRIBUTED (no cleaning), so the report documents what
anyone downloading it would get. Writes a markdown report plus contact sheets
so every claim can be checked by eye.

    python scripts/audit_duplicates.py --raw-root data/raw/kaggle --out reports/kaggle_v2_audit
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.splits import near_duplicate_groups, scan_images  # noqa: E402

TILE = 150


def tile(raw_root: Path, rel: str, caption: str) -> Image.Image:
    with Image.open(raw_root / rel) as im:
        w, h = im.size
        thumb = im.convert("L").resize((TILE, TILE)).convert("RGB")
    canvas = Image.new("RGB", (TILE, TILE + 30), "white")
    canvas.paste(thumb, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((2, TILE + 2), rel[-28:], fill="black")
    draw.text((2, TILE + 15), f"{caption} {w}x{h}", fill="black")
    return canvas


def save_sheet(rows: list[list[Image.Image]], path: Path) -> None:
    width = max(len(r) for r in rows)
    sheet = Image.new("RGB", (width * (TILE + 6), len(rows) * (TILE + 36)), "white")
    for y, row in enumerate(rows):
        for x, t in enumerate(row):
            sheet.paste(t, (x * (TILE + 6), y * (TILE + 36)))
    sheet.save(path)


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hash-size", type=int, default=16)
    ap.add_argument("--thresholds", type=int, nargs="+", default=[3, 8, 16, 20, 24, 28, 32, 36, 40])
    ap.add_argument("--report-threshold", type=int, default=32, help="Threshold for the mixed-label listing")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    df, bits, corrupted = scan_images(args.raw_root, args.hash_size)
    df["folder"] = df["path"].str.split("/").str[0]  # e.g. Training / Testing
    df["file_md5"] = [hashlib.md5((args.raw_root / p).read_bytes()).hexdigest() for p in df["path"]]
    multi_folder = df["folder"].nunique() > 1
    md = [f"# Duplicate audit: `{args.raw_root.as_posix()}`", "",
          f"{len(df)} labelled images scanned, {len(corrupted)} unreadable.", "",
          md_table(pd.crosstab(df["label"], df["folder"]).reset_index()), ""]

    # ---- exact duplicates ----
    md += ["## Exact duplicates", ""]
    for col, name in (("file_md5", "Byte-identical files"), ("pixel_md5", "Pixel-identical images")):
        sizes = df[col].value_counts()
        dup = sizes[sizes > 1]
        md.append(f"- **{name}:** {len(dup)} sets covering {int(dup.sum())} images, "
                  f"so {int(dup.sum() - len(dup))} redundant copies")
    sets = df[df.duplicated("pixel_md5", keep=False)].groupby("pixel_md5")
    if multi_folder:
        md.append(f"- **Pixel-identical sets present in more than one top-level folder** "
                  f"(e.g. Training and Testing): {int((sets['folder'].nunique() > 1).sum())}")
    md.append(f"- **Pixel-identical sets with conflicting labels:** {int((sets['label'].nunique() > 1).sum())}")
    redundant = Counter(df[df.duplicated("pixel_md5")]["label"])
    md += [f"- **Redundant copies by class:** {dict(sorted(redundant.items()))}", ""]

    # ---- near duplicates ----
    md += ["## Near duplicates by threshold", "",
           f"Hamming distance between {args.hash_size}x{args.hash_size} difference hashes "
           f"({args.hash_size ** 2} bits). Groups are connected components: A~B and B~C puts A, B, C together.", ""]
    rows, report_groups, nn = [], None, None
    for thr in args.thresholds:
        grp, nn = near_duplicate_groups(bits, thr)
        d = df.assign(g=grp)
        sizes = d["g"].value_counts()
        multi = sizes[sizes > 1]
        g = d[d["g"].isin(multi.index)].groupby("g")
        row = {"threshold": thr, "groups (size>1)": len(multi), "images in them": int(multi.sum()),
               "largest group": int(sizes.max()), "mixed-label groups": int((g["label"].nunique() > 1).sum())}
        if multi_folder:
            row["groups spanning folders"] = int((g["folder"].nunique() > 1).sum())
        rows.append(row)
        if thr == args.report_threshold:
            report_groups = d
    md += [md_table(pd.DataFrame(rows)), ""]
    df["nn_distance"] = nn

    # ---- mixed-label groups ----
    if report_groups is not None:
        mixed = [x for _, x in report_groups.groupby("g") if x["label"].nunique() > 1]
        md += [f"## Groups mixing labels at threshold {args.report_threshold}", "",
               "Either label noise (same scan, two labels) or chaining through similar-looking "
               "images. Check `mixed_labels.png` before excluding anything.", ""]
        sheet_rows = []
        for x in mixed:
            md.append(f"- group of {len(x)}: " + ", ".join(f"{lbl} x{n}" for lbl, n in Counter(x["label"]).items()))
            minority = x["label"].value_counts().index[-1]
            for _, r in x[x["label"] == minority].iterrows():
                md.append(f"    - `{r['path']}` ({r['label']})")
            shown = pd.concat([grp.head(3) for _, grp in x.groupby("label")])
            sheet_rows.append([tile(args.raw_root, r["path"], r["label"]) for _, r in shown.iterrows()])
        if sheet_rows:
            save_sheet(sheet_rows[:20], args.out / "mixed_labels.png")
            md += ["", "![mixed-label groups](mixed_labels.png)", ""]

    # ---- pairs by distance ----
    b = bits.astype(np.int16)
    sheet_rows = []
    for lo, hi in ((0, 3), (4, 11), (12, 19), (20, 27), (28, 35), (36, 43)):
        idx = np.where((nn >= lo) & (nn <= hi))[0]
        if not len(idx):
            continue
        row = []
        for i in rng.choice(idx, size=min(3, len(idx)), replace=False):
            dist = (b != b[i]).sum(1)
            dist[i] = 10 ** 6
            j = int(dist.argmin())
            row += [tile(args.raw_root, df.at[i, "path"], f"d={dist[j]}"),
                    tile(args.raw_root, df.at[j, "path"], f"d={dist[j]}")]
        sheet_rows.append(row)
    save_sheet(sheet_rows, args.out / "pairs_by_distance.png")
    md += ["## Nearest-neighbour pairs by distance", "",
           "Each row samples three images from a distance band, next to their nearest neighbour. "
           "Use it to judge where 'same image / same patient' ends.", "",
           "![pairs by distance](pairs_by_distance.png)", ""]

    md += ["---", f"Thumbnails are from the audited dataset; credit and licence follow its source."]
    (args.out / "README.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:40]))
    print(f"... full report in {args.out / 'README.md'}")


if __name__ == "__main__":
    main()
