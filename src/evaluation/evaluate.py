"""Evaluate a checkpoint on one split: metrics, confusion matrix, per-image predictions.

Works with both checkpoint formats:
  - vanilla_train.py  -> best.pt
  - lit_train.py      -> checkpoints/best-epochNN.ckpt

    python -m src.evaluation.evaluate --checkpoint experiments/lit_cnn/checkpoints/best-epoch12.ckpt \
        --splits data/splits/kaggle --raw-root data/raw/kaggle --split val --out experiments/lit_cnn/eval_val

Use --split val while developing. Run --split test once, at the end.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.dataset import build_dataloaders
from src.evaluation.metrics import classification_metrics, confusion_matrix
from src.models.custom_cnn import BrainTumorCNN


def load_model(path: Path, num_classes: int, device) -> BrainTumorCNN:
    # weights_only=False: Lightning checkpoints carry training state beyond
    # tensors. Only load checkpoints you produced yourself.
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "state_dict" in ckpt:  # Lightning
        hp = ckpt.get("hyper_parameters", {})
        model = BrainTumorCNN(num_classes=hp.get("num_classes", num_classes), dropout=hp.get("dropout", 0.3))
        state = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    else:  # vanilla
        model = BrainTumorCNN(num_classes=num_classes, dropout=ckpt.get("args", {}).get("dropout", 0.3))
        state = ckpt["model"]
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def predict(model, loader, device) -> np.ndarray:
    probs = []
    for x, _ in loader:
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu())
    return torch.cat(probs).numpy()


def plot_confusion(cm: np.ndarray, classes: list[str], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{row_pct[i, j]:.0%}", ha="center", va="center",
                    color="white" if row_pct[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, classes, _ = build_dataloaders(args.splits, args.raw_root, args.image_size, args.batch_size, args.num_workers)
    loader = loaders[args.split]
    if args.split == "train":
        # The train loader shuffles and augments; evaluate on clean, ordered images instead.
        from torch.utils.data import DataLoader
        from src.data.dataset import MRIDataset, build_transforms, load_stats
        stats = load_stats(args.splits)
        df = pd.read_csv(args.splits / "splits.csv")
        ds = MRIDataset(df[df["split"] == "train"], args.raw_root,
                        build_transforms(args.image_size, stats["mean"], stats["std"], train=False))
        loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers)

    model = load_model(args.checkpoint, len(classes), device)
    probs = predict(model, loader, device)
    y_true = np.asarray(loader.dataset.labels)
    y_pred = probs.argmax(axis=1)

    cm = confusion_matrix(y_true, y_pred, len(classes))
    metrics = classification_metrics(cm, classes)
    metrics.update({"checkpoint": str(args.checkpoint), "split": args.split, "n": int(len(y_true))})

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    preds = pd.DataFrame({"path": loader.dataset.paths, "true": [classes[i] for i in y_true],
                          "pred": [classes[i] for i in y_pred], "confidence": probs.max(axis=1)})
    for i, c in enumerate(classes):
        preds[f"p_{c}"] = probs[:, i]
    preds.to_csv(args.out / "predictions.csv", index=False)
    plot_confusion(cm, classes, args.out / "confusion_matrix.png",
                   f"{args.split}: acc {metrics['accuracy']:.3f}, macro-F1 {metrics['macro_f1']:.3f}")

    print(f"{args.split} n={len(y_true)}  accuracy {metrics['accuracy']:.4f}  macro-F1 {metrics['macro_f1']:.4f}  "
          f"tumour sensitivity {metrics.get('tumour_detection_sensitivity', float('nan')):.4f}")
    print(f"{'class':12s} {'prec':>6s} {'recall':>6s} {'spec':>6s} {'f1':>6s} {'n':>5s}")
    for c, m in metrics["per_class"].items():
        print(f"{c:12s} {m['precision']:6.3f} {m['recall']:6.3f} {m['specificity']:6.3f} {m['f1']:6.3f} {m['support']:5d}")
    wrong = preds[preds["true"] != preds["pred"]].sort_values("confidence", ascending=False)
    print(f"\n{len(wrong)} errors; most confident mistakes:")
    print(wrong.head(5)[["path", "true", "pred", "confidence"]].to_string(index=False))
    print(f"\nwrote metrics.json, predictions.csv, confusion_matrix.png to {args.out}")


if __name__ == "__main__":
    main()
