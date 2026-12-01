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
import fnmatch
import hashlib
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
                gray = img.convert("L")
                rows.append({
                    "path": path.relative_to(raw_root).as_posix(),
                    "label": label,
                    "width": img.width,
                    "height": img.height,
                    "mode": img.mode,
                    # Same decoded pixels = same image, even if the file bytes
                    # differ (re-saved JPEG with different metadata).
                    "pixel_md5": hashlib.md5(gray.tobytes() + f"{img.size}".encode()).hexdigest(),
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


def read_exclusions(path: Path | None) -> dict[str, str]:
    """Exclusion file: one relative image path or glob pattern per line
    (e.g. `*/meningioma/*-aug-*`), with '# reason' after it.

    Lines starting with '#' are comments. Every exclusion needs a written
    reason so the decision can be reviewed later.
    """
    if path is None:
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rel, _, reason = line.partition("#")
        out[rel.strip()] = reason.strip() or "excluded (no reason given)"
    return out


def clean(df: pd.DataFrame, bits: np.ndarray, exclusions: dict[str, str], dedupe_exact: bool, dedupe_near: int = 0):
    """Drop excluded images, pixel-identical copies and (optionally) near-exact
    copies within `dedupe_near` bits (resized / re-encoded versions) before grouping.

    Copies would land in the same split anyway (distance 0), so this is not
    about leakage. It's about weighting: a test image present three times
    counts three times in every metric, and a duplicated training image is
    seen three times as often.
    """
    reasons = pd.Series("", index=df.index)
    for pattern, why in exclusions.items():
        hit = df["path"].map(lambda p: fnmatch.fnmatchcase(p, pattern)) & (reasons == "")
        if not hit.any() and not (df["path"] == pattern).any():
            raise SystemExit(f"Exclusion '{pattern}' matches no image: typo, or a different dataset version?")
        reasons[hit] = f"excluded: {why}"
    excluded = reasons != ""

    if dedupe_exact:
        # Keep the first copy in path order (deterministic), drop the rest.
        # Only among images that survived the exclusion list, so an excluded
        # first copy can't take its duplicates down with it.
        remaining = df[~excluded]
        kept = remaining.drop_duplicates("pixel_md5").set_index("pixel_md5")["path"]
        is_copy = pd.Series(False, index=df.index)
        is_copy[remaining.index] = remaining.duplicated("pixel_md5", keep="first")
        reasons[is_copy] = "exact copy of " + df.loc[is_copy, "pixel_md5"].map(kept)

    if dedupe_near > 0:
        # Same picture at another size or JPEG quality. Keep the largest
        # version (most detail), ties broken by path.
        alive = np.flatnonzero((reasons == "").to_numpy())
        grp, _ = near_duplicate_groups(bits[alive], dedupe_near)
        sub = df.iloc[alive].assign(_g=grp, _px=df["width"].iloc[alive] * df["height"].iloc[alive])
        sub = sub.sort_values(["_g", "_px", "path"], ascending=[True, False, True])
        keeper = sub.groupby("_g")["path"].transform("first")
        near_copy = sub["path"] != keeper
        reasons[sub.index[near_copy]] = f"near copy (<={dedupe_near} bits) of " + keeper[near_copy]

    drop = reasons != ""
    removed = df.loc[drop, ["path", "label"]].assign(reason=reasons[drop])
    keep = ~drop.to_numpy()
    return df[keep].reset_index(drop=True), bits[keep], removed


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
    ap.add_argument("--exclude", type=Path, help="File of image paths to drop, each with a '# reason'")
    ap.add_argument("--dedupe-exact", action=argparse.BooleanOptionalAction, default=True,
                    help="Keep one copy of pixel-identical images (default on)")
    ap.add_argument("--dedupe-near", type=int, default=3,
                    help="Also keep one copy of images within this many bits (resized/re-encoded copies); 0 disables")
    args = ap.parse_args()

    df, bits, corrupted = scan_images(args.raw_root, args.hash_size)
    n_scanned = len(df)
    df, bits, removed = clean(df, bits, read_exclusions(args.exclude), args.dedupe_exact, args.dedupe_near)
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
    removed.to_csv(args.out / "removed.csv", index=False)
    stats = {
        "classes": CLASSES,
        "mean": mean,
        "std": std,
        "image_size_for_stats": args.image_size,
        "n_scanned": n_scanned,
        "n_removed": int(len(removed)),
        "removed_by_reason": {
            "exact_copy": int(removed["reason"].str.startswith("exact copy").sum()),
            "near_copy": int(removed["reason"].str.startswith("near copy").sum()),
            "excluded": int(removed["reason"].str.startswith("excluded").sum()),
        },
        "dedupe_near_bits": args.dedupe_near,
        "removed_by_class": dict(Counter(removed["label"])),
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

    print(f"{n_scanned} images scanned, {len(corrupted)} corrupted (skipped), {len(removed)} removed "
          f"({stats['removed_by_reason']['exact_copy']} exact copies, {stats['removed_by_reason']['near_copy']} near copies, "
          f"{stats['removed_by_reason']['excluded']} excluded) "
          f"-> {len(df)} kept")
    print(nn_distance_report(df["nn_distance"].to_numpy(), args.threshold, args.hash_size ** 2))
    print(f"{stats['n_duplicate_groups']} duplicate groups covering {stats['images_in_duplicate_groups']} images; "
          f"largest group {stats['largest_group']}")
    if len(mixed_label_groups):
        print(f"WARNING: {len(mixed_label_groups)} groups mix labels: likely label noise, inspect these")
    if group_sizes.max() > 0.01 * len(df):
        print("WARNING: a group holds >1% of the data; the threshold may be chaining unrelated images")
    print(pd.crosstab(df["label"], df["split"]).reindex(CLASSES))
    print(f"train intensity mean={mean:.4f} std={std:.4f}")
    print(f"wrote splits.csv, removed.csv and stats.json to {args.out}")


if __name__ == "__main__":
    main()
