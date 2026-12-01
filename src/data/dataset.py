"""Dataset and dataloaders shared by the vanilla and Lightning training scripts."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


class MRIDataset(Dataset):
    """Reads one split from splits.csv. Images are loaded as 1-channel grayscale."""

    def __init__(self, df: pd.DataFrame, raw_root: Path, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label_idx"].tolist()
        self.raw_root = Path(raw_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.raw_root / self.paths[i]) as img:
            x = self.transform(img.convert("L"))
        return x, self.labels[i]


def build_transforms(image_size: int, mean: float, std: float, train: bool):
    """Augmentation is mild on purpose: anatomy must stay plausible.

    Horizontal flips are fine for axial brain MRI (left/right are roughly
    symmetric and laterality is not a label). No vertical flips or large
    rotations: an upside-down brain is not a sample we will ever see.
    """
    base = [T.Resize((image_size, image_size))]
    aug = [
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.1, contrast=0.1),
    ] if train else []
    tail = [T.ToTensor(), T.Normalize([mean], [std])]
    return T.Compose(base + aug + tail)


def load_stats(splits_dir: Path) -> dict:
    return json.loads((Path(splits_dir) / "stats.json").read_text())


def class_weights(df: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights from the TRAIN split, normalised to mean 1."""
    counts = torch.bincount(torch.tensor(df["label_idx"].to_numpy()), minlength=num_classes).float()
    w = counts.sum() / (num_classes * counts.clamp(min=1))
    return w / w.mean()


def build_dataloaders(splits_dir: Path, raw_root: Path, image_size: int, batch_size: int, num_workers: int):
    splits_dir = Path(splits_dir)
    stats = load_stats(splits_dir)
    df = pd.read_csv(splits_dir / "splits.csv")
    mean, std = stats["mean"], stats["std"]

    loaders = {}
    for split in ("train", "val", "test"):
        is_train = split == "train"
        ds = MRIDataset(df[df["split"] == split], raw_root, build_transforms(image_size, mean, std, is_train))
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
        )
    weights = class_weights(df[df["split"] == "train"], len(stats["classes"]))
    return loaders, stats["classes"], weights
