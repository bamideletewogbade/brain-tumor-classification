"""Is the model detecting tumours, or detecting which source an image came from?

In the Kaggle v2 data, 98.5% of no-tumour images come from Br35H (small,
varied sizes) while 91-97% of each tumour class is 512x512 figshare. A CNN can
score well by learning "Br35H look -> no tumour". Two tests:

1. Stratified metrics: tumour sensitivity on 512x512 vs other-size images,
   with Wilson 95% intervals (the second group is small).
2. Intervention: take tumour images the model gets RIGHT, change only the
   acquisition style (downscale to ~Br35H size, re-encode as lower-quality
   JPEG), keep the anatomy. A model that reads tumours should not flip to
   "no tumour". Controls separate resolution from JPEG effects.

    python -m src.evaluation.shortcut_analysis --checkpoint experiments/x/best.pt \
        --splits data/splits/kaggle --raw-root data/raw/kaggle \
        --predictions experiments/x/eval_val/predictions.csv --out experiments/x/shortcut
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.dataset import eval_transform, load_stats
from src.evaluation.evaluate import load_model

TUMOURS = ("glioma", "meningioma", "pituitary")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n (sane at small n and near 0/1)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def fmt_rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.1%} (95% CI {lo:.1%}-{hi:.1%})" if n else "n/a"


def stratified(preds: pd.DataFrame) -> tuple[list[str], dict]:
    lines, out = [], {}
    lines += ["## 1. Metrics by source proxy (image size)", "",
              "| group | class | n | recall |", "|---|---|---|---|"]
    for group, g in preds.groupby("group"):
        for cls, c in g.groupby("true"):
            lines.append(f"| {group} | {cls} | {len(c)} | {(c['pred'] == cls).mean():.3f} |")
    lines.append("")
    for group, g in preds.groupby("group"):
        tum = g[g["true"].isin(TUMOURS)]
        missed = int((tum["pred"] == "no_tumor").sum())
        nt = g[g["true"] == "no_tumor"]
        false_alarm = int((nt["pred"] != "no_tumor").sum())
        out[group] = {"tumours": len(tum), "missed_as_no_tumour": missed,
                      "no_tumour": len(nt), "no_tumour_called_tumour": false_alarm}
        lines.append(f"- **{group}**: tumours called 'no tumour': {fmt_rate(missed, len(tum))}; "
                     f"no-tumour images called a tumour: {fmt_rate(false_alarm, len(nt)) if len(nt) else 'n/a (none)'}")
    lines.append("")
    return lines, out


def degrade(img: Image.Image, size: int | None, quality: int | None) -> Image.Image:
    """Change acquisition style only: optional downscale (keeping aspect), optional JPEG round-trip."""
    img = img.convert("L")
    if size is not None:
        scale = size / max(img.size)
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.Resampling.BILINEAR)
    if quality is not None:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        img = Image.open(buf).convert("L")
    return img


@torch.no_grad()
def predict_images(model, images: list[Image.Image], transform, device, batch: int = 64) -> np.ndarray:
    probs = []
    for i in range(0, len(images), batch):
        x = torch.stack([transform(im) for im in images[i:i + batch]]).to(device)
        probs.append(torch.softmax(model(x), dim=1).cpu())
    return torch.cat(probs).numpy()


def intervention(model, preds, raw_root, transform, classes, device) -> tuple[list[str], dict]:
    nt = classes.index("no_tumor")
    base = preds[(preds["group"] == "512x512") & preds["true"].isin(TUMOURS) & (preds["true"] == preds["pred"])]
    if base.empty:
        return (["## 2. Intervention", "", "Skipped: the model classified no 512x512 tumour image correctly.", ""],
                {})
    originals = []
    for p in base["path"]:
        with Image.open(raw_root / p) as im:
            originals.append(im.convert("L").copy())
    conditions = {
        "unchanged": (None, None),
        "JPEG q75 only (control)": (None, 75),
        "downscale to 225 px only": (225, None),
        "downscale to 225 px + JPEG q75": (225, 75),
        "downscale to 160 px + JPEG q60": (160, 60),
    }
    lines = ["## 2. Intervention: same anatomy, different acquisition style", "",
             f"{len(base)} validation tumour images that are 512x512 and correctly classified. "
             "Each condition changes only resolution and/or JPEG quality.", "",
             "| condition | now called 'no tumour' | still correct |", "|---|---|---|"]
    out = {}
    y = base["true"].map(classes.index).to_numpy()
    for name, (size, q) in conditions.items():
        probs = predict_images(model, [degrade(im, size, q) for im in originals], transform, device)
        pred = probs.argmax(1)
        to_nt, correct = int((pred == nt).sum()), int((pred == y).sum())
        out[name] = {"n": len(base), "to_no_tumour": to_nt, "still_correct": correct,
                     "by_class_to_no_tumour": {c: int(((pred == nt) & (base["true"] == c).to_numpy()).sum()) for c in TUMOURS}}
        lines.append(f"| {name} | {fmt_rate(to_nt, len(base))} | {correct / len(base):.1%} |")
    lines.append("")
    worst = max(out, key=lambda k: out[k]["to_no_tumour"])
    lines.append(f"Flips to 'no tumour' by class under *{worst}*: {out[worst]['by_class_to_no_tumour']}")
    lines.append("")
    return lines, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True, help="predictions.csv from evaluate.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image-size", type=int, default=224)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = load_stats(args.splits)
    classes = stats["classes"]
    model, spec = load_model(args.checkpoint, device, fallback_stats=stats, fallback_image_size=args.image_size)
    transform = eval_transform(spec)  # includes head cropping if the model was trained with it

    preds = pd.read_csv(args.predictions)
    sizes = pd.read_csv(args.splits / "splits.csv")[["path", "width", "height"]]
    preds = preds.merge(sizes, on="path", how="left")
    preds["group"] = np.where((preds["width"] == 512) & (preds["height"] == 512), "512x512", "other size")

    md = ["# Shortcut analysis", "", f"Checkpoint `{args.checkpoint.as_posix()}`, {len(preds)} predictions.", ""]
    l1, s1 = stratified(preds)
    l2, s2 = intervention(model, preds, args.raw_root, transform, classes, device)
    md += l1 + l2

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "README.md").write_text("\n".join(md), encoding="utf-8")
    (args.out / "shortcut.json").write_text(json.dumps({"stratified": s1, "intervention": s2}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
