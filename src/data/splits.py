"""Build leakage-aware train / val / test splits.

Why this file exists
--------------------
Neither the Kaggle 7,023-image set nor BRISC ships patient IDs, so a true
patient-level split is not possible. The Kaggle set is also a merge of three
older collections (figshare, SARTAJ, Br35H) and is known to contain exact and
near-duplicate images, including across its own Training/ and Testing/ folders.

The best proxy we have: fingerprint every image with a perceptual hash, link
images whose fingerprints are close, and split by those groups so no duplicate
cluster can sit on both sides of the train/test line. Adjacent slices from the
same scan often land in the same group too, which is exactly what we want.

Usage
-----
    python -m src.data.splits --raw-root data/raw/kaggle --out data/splits/kaggle
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]

# Folder names used by the public datasets, mapped to our class names.
ALIASES = {
    "glioma": "glioma",
    "glioma_tumor": "glioma",
    "meningioma": "meningioma",
    "meningioma_tumor": "meningioma",
    "pituitary": "pituitary",
    "pituitary_tumor": "pituitary",
    "notumor": "no_tumor",
    "no_tumor": "no_tumor",
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def label_from_path(path: Path) -> str | None:
    """Return the class from the nearest parent folder that names one."""
    for parent in path.parents:
        label = ALIASES.get(parent.name.lower())
        if label:
            return label
    return None


def dhash_bits(img: Image.Image, hash_size: int = 16) -> np.ndarray:
    """Difference hash: does each pixel get brighter than its right neighbour?

    16x16 = 256 bits. A 64-bit hash is too coarse for MRI: many unrelated
    axial slices look alike at 9x8 pixels and would be wrongly merged.
    """
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    px = np.asarray(small, dtype=np.int16)
    return (px[:, 1:] > px[:, :-1]).flatten()


def scan_images(raw_root: Path, hash_size: int) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    rows, hashes, corrupted = [], [], []
    for path in sorted(raw_root.rglob("*")):
        if path.suffix.lower() not in IMG_EXTS:
            continue
        label = label_from_path(path.relative_to(raw_root.parent))
        if label is None:
            continue
        try:
            with Image.open(path) as img:
                img.load()
                rows.append({
                    "path": path.relative_to(raw_root).as_posix(),
                    "label": label,
                    "width": img.width,
                    "height": img.height,
                    "mode": img.mode,
                })
                hashes.append(dhash_bits(img, hash_size))
        except (UnidentifiedImageError, OSError):
            corrupted.append(path.relative_to(raw_root).as_posix())
    if not rows:
        raise SystemExit(f"No labelled images found under {raw_root}")
    return pd.DataFrame(rows), np.stack(hashes), corrupted


def near_duplicate_groups(bits: np.ndarray, threshold: int, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Union-find over all pairs with Hamming distance <= threshold.

    Hamming distance via one matrix product: for 0/1 vectors a and b,
    |a xor b| = sum(a) + sum(b) - 2 * (a . b). That keeps 7,000 images
    (24M pairs) to a few seconds on a CPU.

    Returns (group id per image, distance from each image to its nearest
    other image). The second array is what tells you where to put the
    threshold: see nn_distance_report().
    """
    n = len(bits)
    parent = np.arange(n)
    nn_dist = np.full(n, np.inf)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    b = bits.astype(np.float32)
    ones = b.sum(axis=1)
    for start in range(0, n, chunk):
        block = b[start:start + chunk]
        ham = ones[start:start + chunk, None] + ones[None, :] - 2.0 * (block @ b.T)
        local = np.arange(len(block))
        ham[local, local + start] = np.inf  # ignore each image's distance to itself
        nn_dist[start:start + len(block)] = ham.min(axis=1)
        rows, cols = np.nonzero(ham <= threshold)
        for r, c in zip(rows + start, cols):
            if c > r:
                ra, rb = find(r), find(c)
                if ra != rb:
                    parent[rb] = ra
    return np.array([find(i) for i in range(n)]), np.rint(nn_dist).astype(int)


def nn_distance_report(nn_dist: np.ndarray, threshold: int, n_bits: int, bin_width: int = 4) -> str:
    """Text histogram of nearest-neighbour distances.

    Real duplicates pile up near 0; distinct images sit far away. A good
    threshold falls in the empty gap between the two humps. If there is no
    gap, no threshold is safe and the hash needs rethinking.
    """
    top = min(n_bits, int(nn_dist.max()) + bin_width)
    edges = np.arange(0, top + bin_width, bin_width)
    counts, _ = np.histogram(nn_dist, bins=edges)
    scale = max(1, counts.max() // 40)
    lines = [f"nearest-neighbour Hamming distance (of {n_bits} bits), '|' marks the threshold {threshold}:"]
    for lo, hi, c in zip(edges[:-1], edges[1:], counts):
        mark = " |" if lo <= threshold < hi else "  "
        lines.append(f"  {lo:4d}-{hi - 1:<4d}{mark} {c:6d} {'#' * int(np.ceil(c / scale))}")
    return "\n".join(lines)


def assign_splits(df: pd.DataFrame, test_frac: float, val_frac: float, seed: int) -> pd.Series:
    """Group-aware, class-stratified split. Fractions are approximate."""
    split = pd.Series("train", index=df.index)
    y, groups = df["label"].to_numpy(), df["group"].to_numpy()

    outer = StratifiedGroupKFold(n_splits=round(1 / test_frac), shuffle=True, random_state=seed)
    rest_idx, test_idx = next(outer.split(df, y, groups))
    split.iloc[test_idx] = "test"

    inner_splits = max(2, round((1 - test_frac) / val_frac))
    inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    _, val_rel = next(inner.split(df.iloc[rest_idx], y[rest_idx], groups[rest_idx]))
    split.iloc[rest_idx[val_rel]] = "val"
    return split


def intensity_stats(df: pd.DataFrame, raw_root: Path, image_size: int, max_images: int, seed: int):
    """Mean/std of pixel intensity on TRAIN images only (never val/test)."""
    train = df[df["split"] == "train"]
    sample = train.sample(min(max_images, len(train)), random_state=seed)
    total, total_sq, count = 0.0, 0.0, 0
    for rel in sample["path"]:
        with Image.open(raw_root / rel) as img:
            px = np.asarray(img.convert("L").resize((image_size, image_size)), dtype=np.float64) / 255.0
        total += px.sum()
        total_sq += (px ** 2).sum()
        count += px.size
    mean = total / count
    std = (total_sq / count - mean ** 2) ** 0.5
    return float(mean), float(std)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", type=Path, required=True, help="Folder holding the class subfolders (any depth)")
    ap.add_argument("--out", type=Path, required=True, help="Where to write splits.csv and stats.json")
    ap.add_argument("--hash-size", type=int, default=16)
    # 20 of 256 bits: re-encoded, re-brightened copies differed by up to 16 bits
    # in the synthetic test, distinct images by 42+. Check the printed histogram
    # on every new dataset and move this into the gap it shows.
    ap.add_argument("--threshold", type=int, default=20, help="Max differing bits (of hash_size^2) to call two images duplicates")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df, bits, corrupted = scan_images(args.raw_root, args.hash_size)
    df["group"], df["nn_distance"] = near_duplicate_groups(bits, args.threshold)
    df["split"] = assign_splits(df, args.test_frac, args.val_frac, args.seed)
    df["label_idx"] = df["label"].map(CLASSES.index)

    # Safety check: every group lives in exactly one split.
    leaking = df.groupby("group")["split"].nunique()
    assert (leaking == 1).all(), f"{(leaking > 1).sum()} groups straddle splits"

    group_sizes = df["group"].value_counts()
    dup_groups = group_sizes[group_sizes > 1]
    mixed_label_groups = df.groupby("group")["label"].nunique()
    mixed_label_groups = mixed_label_groups[mixed_label_groups > 1]

    mean, std = intensity_stats(df, args.raw_root, args.image_size, max_images=2000, seed=args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "splits.csv", index=False)
    stats = {
        "classes": CLASSES,
        "mean": mean,
        "std": std,
        "image_size_for_stats": args.image_size,
        "n_images": int(len(df)),
        "n_corrupted": len(corrupted),
        "corrupted": corrupted,
        "hash_size": args.hash_size,
        "threshold": args.threshold,
        "n_groups": int(df["group"].nunique()),
        "n_duplicate_groups": int(len(dup_groups)),
        "images_in_duplicate_groups": int(dup_groups.sum()),
        "largest_group": int(group_sizes.max()),
        "nn_distance_percentiles": {
            str(p): float(np.percentile(df["nn_distance"], p)) for p in (1, 5, 25, 50)
        },
        "mixed_label_groups": int(len(mixed_label_groups)),
        "counts": {s: dict(Counter(df.loc[df["split"] == s, "label"])) for s in ("train", "val", "test")},
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))

    print(f"{len(df)} images, {len(corrupted)} corrupted (skipped)")
    print(nn_distance_report(df["nn_distance"].to_numpy(), args.threshold, args.hash_size ** 2))
    print(f"{stats['n_duplicate_groups']} duplicate groups covering {stats['images_in_duplicate_groups']} images; "
          f"largest group {stats['largest_group']}")
    if len(mixed_label_groups):
        print(f"WARNING: {len(mixed_label_groups)} groups mix labels: likely label noise, inspect these")
    if group_sizes.max() > 0.01 * len(df):
        print("WARNING: a group holds >1% of the data; the threshold may be chaining unrelated images")
    print(pd.crosstab(df["label"], df["split"]).reindex(CLASSES))
    print(f"train intensity mean={mean:.4f} std={std:.4f}")
    print(f"wrote {args.out / 'splits.csv'} and {args.out / 'stats.json'}")


if __name__ == "__main__":
    main()
