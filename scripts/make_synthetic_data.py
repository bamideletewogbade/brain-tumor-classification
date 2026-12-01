"""Generate fake "MRI-like" images to smoke-test the pipeline. NOT medical data.

Each image is a noisy grey ellipse (the "brain") with a bright blob whose
position and shape depend on the class. Layout mirrors the Kaggle dataset
(Training/<class>/, Testing/<class>/) and deliberately plants near-duplicate
copies across Training/ and Testing/, so we can check that splits.py catches
them.

    python scripts/make_synthetic_data.py --out data/synthetic
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

FOLDERS = {"glioma": "glioma", "meningioma": "meningioma", "pituitary": "pituitary", "no_tumor": "notumor"}


def draw(label: str, rng: np.random.Generator, size: int = 256) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy, cx = size / 2 + rng.uniform(-12, 12, 2)
    ay, ax = rng.uniform(0.36, 0.44, 2) * size
    brain = ((yy - cy) / ay) ** 2 + ((xx - cx) / ax) ** 2 <= 1.0

    img = np.zeros((size, size), np.float32)
    img[brain] = 0.35 + 0.1 * rng.standard_normal(brain.sum())
    # Low-frequency texture so every image has a distinct fingerprint.
    for _ in range(6):
        gy, gx = rng.uniform(0, size, 2)
        img += 0.12 * np.exp(-((yy - gy) ** 2 + (xx - gx) ** 2) / (2 * rng.uniform(10, 35) ** 2)) * brain

    if label != "no_tumor":
        if label == "glioma":       # irregular, inside a hemisphere
            ty, tx = cy + rng.uniform(-0.4, 0.2) * ay, cx + rng.choice([-1, 1]) * rng.uniform(0.2, 0.5) * ax
            r = rng.uniform(14, 26)
        elif label == "meningioma":  # round, against the edge of the brain
            angle = rng.uniform(0, 2 * np.pi)
            ty, tx = cy + 0.82 * ay * np.sin(angle), cx + 0.82 * ax * np.cos(angle)
            r = rng.uniform(10, 18)
        else:                        # pituitary: small, central, low
            ty, tx = cy + rng.uniform(0.15, 0.3) * ay, cx + rng.uniform(-6, 6)
            r = rng.uniform(6, 10)
        dist = np.sqrt((yy - ty) ** 2 + ((xx - tx) * rng.uniform(0.8, 1.25)) ** 2)
        img += 0.5 * np.clip(1 - dist / r, 0, 1) ** 0.5

    img += 0.03 * rng.standard_normal(img.shape)
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), mode="L")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--per-class", type=int, default=80)
    ap.add_argument("--dups-per-class", type=int, default=5, help="Near-duplicates copied from Training into Testing")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    for label, folder in FOLDERS.items():
        train_dir, test_dir = args.out / "Training" / folder, args.out / "Testing" / folder
        train_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)
        n_test = args.per_class // 5
        images = [draw(label, rng) for _ in range(args.per_class)]
        for i, img in enumerate(images[n_test:]):
            img.save(train_dir / f"{folder}_{i:04d}.jpg", quality=95)
        for i, img in enumerate(images[:n_test]):
            img.save(test_dir / f"{folder}_{i:04d}.jpg", quality=95)
        # Leakage bait: a re-encoded, slightly brighter copy of a training image.
        for i, img in enumerate(images[n_test:n_test + args.dups_per_class]):
            ImageEnhance.Brightness(img).enhance(1.05).save(test_dir / f"{folder}_dup_{i:04d}.jpg", quality=80)

    print(f"wrote synthetic dataset to {args.out}")


if __name__ == "__main__":
    main()
