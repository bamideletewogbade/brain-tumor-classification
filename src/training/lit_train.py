"""Train the custom CNN with PyTorch Lightning. Same data, same model, same
hyperparameters as vanilla_train.py, so the two runs should be comparable.

    python -m src.training.lit_train --splits data/splits/kaggle --raw-root data/raw/kaggle
    python -m src.training.lit_train ... --logger wandb      # needs `pip install wandb`
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from src.data.dataset import build_dataloaders
from src.training.lit_module import LitClassifier


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("experiments/lit_cnn"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--class-weights", action="store_true")
    ap.add_argument("--patience", type=int, default=8, help="Early-stopping patience in epochs")
    ap.add_argument("--logger", choices=["csv", "wandb"], default="csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop-head", action="store_true", help="Crop each image to the head and pad to square")
    ap.add_argument("--style-aug", action="store_true", help="Random downscale/blur/JPEG during training")
    ap.add_argument("--eval-test", action="store_true", help="Evaluate the best checkpoint on the test split")
    args = ap.parse_args()

    L.seed_everything(args.seed, workers=True)
    loaders, classes, weights, spec = build_dataloaders(
        args.splits, args.raw_root, args.image_size, args.batch_size, args.num_workers,
        crop_head=args.crop_head, style_aug=args.style_aug,
    )

    model = LitClassifier(
        num_classes=len(classes),
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        max_epochs=args.epochs,
        class_weights=weights if args.class_weights else None,
        preprocess=spec,
    )

    if args.logger == "wandb":
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(project="brain-tumor-classification", save_dir=str(args.out))
    else:
        logger = CSVLogger(save_dir=str(args.out), name="logs")

    checkpoint = ModelCheckpoint(
        dirpath=args.out / "checkpoints",
        filename="best-epoch{epoch:02d}",
        auto_insert_metric_name=False,
        monitor="val/macro_f1",
        mode="max",
        save_top_k=1,
    )
    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices="auto",
        precision="16-mixed" if torch.cuda.is_available() else "32-true",
        logger=logger,
        callbacks=[
            checkpoint,
            EarlyStopping(monitor="val/macro_f1", mode="max", patience=args.patience),
            LearningRateMonitor(logging_interval="epoch"),
        ],
        log_every_n_steps=10,
    )
    trainer.fit(model, train_dataloaders=loaders["train"], val_dataloaders=loaders["val"])
    print(f"best val macro-F1 {checkpoint.best_model_score:.4f}; checkpoint at {checkpoint.best_model_path}")

    if args.eval_test:
        trainer.test(model, dataloaders=loaders["test"], ckpt_path="best")


if __name__ == "__main__":
    main()
