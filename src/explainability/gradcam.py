"""Grad-CAM: which parts of the image drove the prediction?

For the last conv layer's feature maps A_k (14x14 at 224 px input) and the
score y_c of the class c being explained:

    w_k   = mean over pixels of d y_c / d A_k      (how much map k matters for c)
    CAM   = ReLU( sum_k w_k * A_k )                 (keep evidence FOR the class)

upsampled to the input size. It shows where the evidence is, not why, and a
heatmap on the tumour does not prove the model "understands" tumours. Its
value here is the opposite case: heat outside the brain is a red flag.

    python -m src.explainability.gradcam --checkpoint experiments/x/best.pt \
        --splits data/splits/kaggle --raw-root data/raw/kaggle \
        --predictions experiments/x/eval_val/predictions.csv --out experiments/x/gradcam
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.dataset import display_image, eval_transform, load_stats
from src.evaluation.evaluate import load_model

TUMOURS = ("glioma", "meningioma", "pituitary")


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        layer.register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:  # plain predictions run under no_grad; nothing to hook then
            output.register_hook(lambda g: setattr(self, "gradients", g))

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int, np.ndarray]:
        """x: (1, C, H, W). Returns (cam in [0,1] at HxW, explained class, softmax probs)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        c = int(logits.argmax(1)) if class_idx is None else class_idx
        logits[0, c].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        return cam / cam.max() if cam.max() > 0 else cam, c, probs


def last_conv_relu(model) -> torch.nn.Module:
    """Output of the last ReLU before the final max-pool: 14x14 maps at 224 px."""
    block = model.features[-1]
    relus = [m for m in block if isinstance(m, torch.nn.ReLU)]
    return relus[-1]


def brain_mask(gray: np.ndarray) -> np.ndarray:
    """Rough foreground mask: pixels brighter than 10% of the image max, after a small blur.
    MRI background is near-black, so this captures head + skull. Good enough to ask
    'is the heat on the head or on the empty border?'."""
    t = torch.from_numpy(gray)[None, None].float()
    blurred = F.avg_pool2d(t, 7, stride=1, padding=3)[0, 0].numpy()
    return blurred > 0.1 * blurred.max()


def overlay(gray: np.ndarray, cam: np.ndarray) -> np.ndarray:
    import matplotlib.cm as cm
    heat = cm.jet(cam)[..., :3]
    base = np.repeat(gray[..., None], 3, axis=2)
    return np.clip(0.55 * base + 0.45 * heat, 0, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--per-row", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cpu")  # hooks + per-image backward; CPU is plenty for a few hundred images
    stats = load_stats(args.splits)
    classes = stats["classes"]
    model, spec = load_model(args.checkpoint, device, fallback_stats=stats, fallback_image_size=args.image_size)
    tf = eval_transform(spec)
    gc = GradCAM(model, last_conv_relu(model))

    preds = pd.read_csv(args.predictions).merge(
        pd.read_csv(args.splits / "splits.csv")[["path", "width", "height"]], on="path")
    preds["group"] = np.where((preds.width == 512) & (preds.height == 512), "512x512", "other size")
    is_tum = preds["true"].isin(TUMOURS)
    rng = np.random.default_rng(args.seed)

    def pick(mask, k):
        idx = np.flatnonzero(mask.to_numpy())
        return preds.iloc[rng.choice(idx, size=min(k, len(idx)), replace=False)] if len(idx) else preds.iloc[[]]

    panels = {
        "Missed tumours (true tumour -> 'no tumour')": preds[is_tum & (preds["pred"] == "no_tumor")],
        "Other-size tumours, correct": pick(is_tum & (preds.group == "other size") & (preds["true"] == preds["pred"]), args.per_row),
        "512x512 tumours, correct": pick(is_tum & (preds.group == "512x512") & (preds["true"] == preds["pred"]), args.per_row),
        "No tumour, correct": pick((preds["true"] == "no_tumor") & (preds["pred"] == "no_tumor"), args.per_row),
    }

    # Quantify on ALL images of each panel's population, not just the shown tiles.
    populations = {
        "missed tumours": preds[is_tum & (preds["pred"] == "no_tumor")],
        "correct tumours, 512x512": preds[is_tum & (preds.group == "512x512") & (preds["true"] == preds["pred"])],
        "correct tumours, other size": preds[is_tum & (preds.group == "other size") & (preds["true"] == preds["pred"])],
        "correct no tumour": preds[(preds["true"] == "no_tumor") & (preds["pred"] == "no_tumor")],
    }

    def explain(path: str):
        with Image.open(args.raw_root / path) as im:
            g = im.convert("L")
            x = tf(g)[None].to(device)
            gray = display_image(g, spec)  # what the network saw (cropped if the model crops)
        cam, c, probs = gc(x)
        return gray, cam, c, probs

    # Heat share outside the head depends on how much of the frame IS background,
    # which differs by source. So also report heat share / area share:
    # 1.0 = heat spread like uniform noise, <1 = heat avoids background, >1 = drawn to it.
    summary = {}
    for name, pop in populations.items():
        outside, area, ratio = [], [], []
        for p in pop["path"]:
            gray, cam, _, _ = explain(p)
            m = brain_mask(gray)
            h = float(cam[~m].sum() / max(cam.sum(), 1e-8))
            a = float((~m).mean())
            outside.append(h)
            area.append(a)
            ratio.append(h / a if a > 0.02 else np.nan)
        summary[name] = {
            "n": len(pop),
            "heat_outside_head_mean": float(np.mean(outside)) if outside else None,
            "background_area_mean": float(np.mean(area)) if area else None,
            "heat_to_area_ratio_median": float(np.nanmedian(ratio)) if ratio else None,
        }

    rows = [(name, df.head(args.per_row * 2)) for name, df in panels.items() if len(df)]
    n_rows = sum(int(np.ceil(len(df) / args.per_row)) for _, df in rows)
    fig, axes = plt.subplots(n_rows, args.per_row, figsize=(2.4 * args.per_row, 2.75 * n_rows), squeeze=False)
    r = 0
    for name, df in rows:
        recs = list(df.itertuples())
        for start in range(0, len(recs), args.per_row):
            for j in range(args.per_row):
                ax = axes[r, j]
                ax.set_xticks([]); ax.set_yticks([])
                if start + j >= len(recs):
                    ax.axis("off")
                    continue
                rec = recs[start + j]
                gray, cam, c, probs = explain(rec.path)
                ax.imshow(overlay(gray, cam))
                ax.set_title(f"true {rec.true}\npred {classes[c]} {probs[c]:.0%}", fontsize=8)
                ax.set_xlabel(f"{rec.path.split('/')[-1]} ({rec.width}x{rec.height})", fontsize=6)
            if start == 0:
                axes[r, 0].set_ylabel(name, fontsize=8, rotation=90)
            r += 1
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "gradcam_gallery.png", dpi=110)
    (args.out / "gradcam_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{'population':32s} {'n':>4s}  {'heat outside head':>17s}  {'background area':>15s}  {'heat/area (median)':>18s}")
    def fmt(x, spec):
        return format(x, spec) if x is not None and not np.isnan(x) else "n/a".rjust(int(spec.split(".")[0]))
    for k, v in summary.items():
        print(f"{k:32s} {v['n']:4d}  {fmt(v['heat_outside_head_mean'], '17.3f')}  "
              f"{fmt(v['background_area_mean'], '15.3f')}  {fmt(v['heat_to_area_ratio_median'], '18.2f')}")
    print(f"wrote {args.out / 'gradcam_gallery.png'}")


if __name__ == "__main__":
    main()
