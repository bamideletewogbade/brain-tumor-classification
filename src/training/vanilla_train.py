"""Train the custom CNN with a hand-written PyTorch loop.

Every step Lightning will later automate is spelled out here:
device placement, train/eval mode, zero_grad -> forward -> loss -> backward ->
step, LR scheduling, metric aggregation, checkpointing the best epoch.

    python -m src.training.vanilla_train --splits data/splits/kaggle --raw-root data/raw/kaggle

The test split is NOT touched unless you pass --eval-test. Pick your model on
validation; look at test once, at the end, or it stops being a test.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data.dataset import build_dataloaders
from src.evaluation.metrics import classification_metrics, confusion_matrix
from src.models.custom_cnn import BrainTumorCNN


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, classes, optimizer=None) -> dict:
    """One pass over `loader`. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)  # switches Dropout and BatchNorm behaviour
    total_loss, n, preds, targets = 0.0, 0, [], []

    with torch.set_grad_enabled(training):  # no graph is built during eval
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            logits = model(x)                    # forward pass
            loss = criterion(logits, y)          # mean cross-entropy over the batch

            if training:
                optimizer.zero_grad(set_to_none=True)  # gradients accumulate by default
                loss.backward()                         # backprop: d(loss)/d(every weight)
                optimizer.step()                        # w <- w - lr * (adjusted) gradient

            total_loss += loss.item() * x.size(0)
            n += x.size(0)
            preds.append(logits.argmax(dim=1).cpu())
            targets.append(y.cpu())

    cm = confusion_matrix(torch.cat(targets), torch.cat(preds), len(classes))
    metrics = classification_metrics(cm, classes)
    metrics["loss"] = total_loss / max(n, 1)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("experiments/vanilla_cnn"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--class-weights", action="store_true", help="Weight the loss by inverse class frequency")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop-head", action="store_true", help="Crop each image to the head and pad to square")
    ap.add_argument("--style-aug", action="store_true", help="Random downscale/blur/JPEG during training")
    ap.add_argument("--eval-test", action="store_true", help="Evaluate the best checkpoint on the test split")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, classes, weights, spec = build_dataloaders(
        args.splits, args.raw_root, args.image_size, args.batch_size, args.num_workers,
        crop_head=args.crop_head, style_aug=args.style_aug,
    )

    model = BrainTumorCNN(num_classes=len(classes), dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device) if args.class_weights else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.out.mkdir(parents=True, exist_ok=True)
    best_f1, history = -1.0, []
    print(f"device={device} train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_m = run_epoch(model, loaders["train"], criterion, device, classes, optimizer)
        val_m = run_epoch(model, loaders["val"], criterion, device, classes)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history.append({
            "epoch": epoch, "lr": lr,
            "train_loss": train_m["loss"], "train_acc": train_m["accuracy"],
            "val_loss": val_m["loss"], "val_acc": val_m["accuracy"], "val_macro_f1": val_m["macro_f1"],
        })
        improved = val_m["macro_f1"] > best_f1
        if improved:
            best_f1 = val_m["macro_f1"]
            # Plain types only, so torch.load(weights_only=True) can read it back.
            run_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            torch.save({"model": model.state_dict(), "epoch": epoch, "classes": classes, "args": run_args,
                        "preprocess": spec, "val_metrics": {k: val_m[k] for k in ("accuracy", "macro_f1", "loss")}},
                       args.out / "best.pt")
        print(f"epoch {epoch:3d} | lr {lr:.2e} | train loss {train_m['loss']:.4f} acc {train_m['accuracy']:.3f} "
              f"| val loss {val_m['loss']:.4f} acc {val_m['accuracy']:.3f} f1 {val_m['macro_f1']:.3f}"
              f"{'  *' if improved else ''} | {time.time() - t0:.1f}s")

    (args.out / "history.json").write_text(json.dumps(history, indent=2, default=str))
    print(f"best val macro-F1 {best_f1:.4f}; checkpoint at {args.out / 'best.pt'}")

    if args.eval_test:
        ckpt = torch.load(args.out / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        test_m = run_epoch(model, loaders["test"], criterion, device, classes)
        (args.out / "test_metrics.json").write_text(json.dumps(test_m, indent=2))
        print(f"TEST (epoch {ckpt['epoch']}): acc {test_m['accuracy']:.4f} macro-F1 {test_m['macro_f1']:.4f} "
              f"tumour sensitivity {test_m.get('tumour_detection_sensitivity', float('nan')):.4f}")


if __name__ == "__main__":
    main()
