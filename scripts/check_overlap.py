"""Is an "external" dataset really external? Fingerprint it against the training source.

For every image in --external, find its nearest image in --reference (all of
it, before any cleaning) by 256-bit difference hash, and check exact pixel
matches. Writes a per-image CSV, a distance histogram and a contact sheet of
the closest pairs so the threshold can be judged by eye.

    python scripts/check_overlap.py --reference data/raw/kaggle \
        --external data/external/bdneuro_mri --out reports/bdneuro_overlap
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from audit_duplicates import save_sheet, tile  # noqa: E402
from src.data.splits import scan_images  # noqa: E402


def nearest(a_bits: np.ndarray, b_bits: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """For each row of a, the index of and Hamming distance to its nearest row of b."""
    a, b = a_bits.astype(np.float32), b_bits.astype(np.float32)
    ones_b = b.sum(1)
    idx, dist = np.empty(len(a), int), np.empty(len(a), int)
    for s in range(0, len(a), chunk):
        blk = a[s:s + chunk]
        ham = blk.sum(1)[:, None] + ones_b[None, :] - 2 * blk @ b.T
        j = ham.argmin(1)
        idx[s:s + chunk], dist[s:s + chunk] = j, np.rint(ham[np.arange(len(blk)), j]).astype(int)
    return idx, dist


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--external", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hash-size", type=int, default=16)
    args = ap.parse_args()

    ref, ref_bits, _ = scan_images(args.reference, args.hash_size)
    ext, ext_bits, bad = scan_images(args.external, args.hash_size)
    j, d = nearest(ext_bits, ref_bits)
    ext["nearest_ref"] = ref["path"].to_numpy()[j]
    ext["nearest_ref_label"] = ref["label"].to_numpy()[j]
    ext["distance"] = d
    ext["exact_pixel_match"] = ext["pixel_md5"].isin(set(ref["pixel_md5"]))
    ext["split"] = ext["path"].str.split("/").str[0]

    args.out.mkdir(parents=True, exist_ok=True)
    ext.drop(columns=["pixel_md5"]).to_csv(args.out / "overlap.csv", index=False)

    n = len(ext)
    print(f"external: {n} images ({len(bad)} unreadable) | reference: {len(ref)} images")
    print(f"exact pixel matches: {int(ext['exact_pixel_match'].sum())}")
    for t in (3, 8, 12, 16, 20, 24, 32, 40):
        k = int((d <= t).sum())
        print(f"  nearest reference image within {t:2d} bits: {k:5d} ({k / n:.1%})")
    edges = np.arange(0, 132, 8)
    counts, _ = np.histogram(d, bins=edges)
    print("distance histogram (external -> nearest reference):")
    for lo, c in zip(edges[:-1], counts):
        print(f"  {lo:3d}-{lo + 7:<3d} {c:5d} {'#' * int(np.ceil(c / max(1, counts.max() / 50)))}")
    print("by split, share within 20 bits:", ext.assign(close=d <= 20).groupby("split")["close"].mean().round(3).to_dict())

    # Contact sheet: sample pairs across distance bands
    rng = np.random.default_rng(0)
    rows = []
    for lo, hi in ((0, 7), (8, 19), (20, 31), (32, 43), (44, 59)):
        sel = ext[(ext["distance"] >= lo) & (ext["distance"] <= hi)]
        if sel.empty:
            continue
        row = []
        for _, r in sel.iloc[rng.choice(len(sel), size=min(3, len(sel)), replace=False)].iterrows():
            row += [tile(args.external, r["path"], f"ext d={r['distance']}"),
                    tile(args.reference, r["nearest_ref"], "train src")]
        rows.append(row)
    if rows:
        save_sheet(rows, args.out / "closest_pairs.png")
    print(f"wrote {args.out / 'overlap.csv'} and closest_pairs.png")


if __name__ == "__main__":
    main()
