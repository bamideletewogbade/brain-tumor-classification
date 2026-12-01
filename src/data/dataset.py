"""Dataset, transforms and dataloaders shared by training, evaluation and the API.

The preprocessing a model was trained with is captured in a small "spec" dict
that is saved inside every checkpoint:

    {"image_size": 224, "mean": 0.18, "std": 0.20, "crop_head": False}

Evaluation and the inference API rebuild the exact eval transform from it, so
a model can never be served with different preprocessing than it was trained on.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.data.preprocess import CropToHead, RandomAcquisitionStyle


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


def build_transforms(image_size: int, mean: float, std: float, train: bool,
                     crop_head: bool = False, style_aug: bool = False):
    """Augmentation is mild on purpose: anatomy must stay plausible.

    Horizontal flips are fine for axial brain MRI (left/right are roughly
    symmetric and laterality is not a label). No vertical flips or large
    rotations: an upside-down brain is not a sample we will ever see.
    Order: crop to head -> (train) acquisition-style noise -> resize -> geometry/intensity aug.
    """
    pre = [CropToHead()] if crop_head else []
    style = [RandomAcquisitionStyle()] if (train and style_aug) else []
    base = [T.Resize((image_size, image_size))]
    aug = [
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.1, contrast=0.1),
    ] if train else []
    tail = [T.ToTensor(), T.Normalize([mean], [std])]
    return T.Compose(pre + style + base + aug + tail)


def eval_transform(spec: dict):
    """The deterministic transform for a saved preprocessing spec."""
    return build_transforms(spec["image_size"], spec["mean"], spec["std"], train=False,
                            crop_head=spec.get("crop_head", False))


def display_image(img: Image.Image, spec: dict) -> np.ndarray:
    """What the network sees, before normalisation, as a float array in [0, 1]."""
    img = img.convert("L")
    if spec.get("crop_head", False):
        img = CropToHead()(img)
    img = img.resize((spec["image_size"], spec["image_size"]), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def load_stats(splits_dir: Path) -> dict:
    return json.loads((Path(splits_dir) / "stats.json").read_text())


def class_weights(df: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights from the TRAIN split, normalised to mean 1."""
    counts = torch.bincount(torch.tensor(df["label_idx"].to_numpy()), minlength=num_classes).float()
    w = counts.sum() / (num_classes * counts.clamp(min=1))
    return w / w.mean()


def cropped_intensity_stats(train_df: pd.DataFrame, raw_root: Path, image_size: int,
                            n: int = 800, seed: int = 42) -> tuple[float, float]:
    """Mean/std after head cropping, on TRAIN images only. Cropping removes
    background, so the stats in stats.json (uncropped) no longer apply."""
    crop = CropToHead()
    sample = train_df.sample(min(n, len(train_df)), random_state=seed)
    total = total_sq = count = 0.0
    for rel in sample["path"]:
        with Image.open(Path(raw_root) / rel) as img:
            a = np.asarray(crop(img.convert("L")).resize((image_size, image_size)), dtype=np.float64) / 255.0
        total += a.sum()
        total_sq += (a ** 2).sum()
        count += a.size
    mean = total / count
    return float(mean), float((total_sq / count - mean ** 2) ** 0.5)


def build_dataloaders(splits_dir: Path, raw_root: Path, image_size: int, batch_size: int, num_workers: int,
                      crop_head: bool = False, style_aug: bool = False):
    """Returns (loaders, classes, class_weights, preprocessing spec)."""
    splits_dir = Path(splits_dir)
    stats = load_stats(splits_dir)
    df = pd.read_csv(splits_dir / "splits.csv")
    train_df = df[df["split"] == "train"]
    if crop_head:
        mean, std = cropped_intensity_stats(train_df, raw_root, image_size)
    else:
        mean, std = stats["mean"], stats["std"]
    spec = {"image_size": image_size, "mean": mean, "std": std, "crop_head": crop_head,
            "style_aug_in_training": style_aug, "classes": stats["classes"]}

    loaders = {}
    for split in ("train", "val", "test"):
        is_train = split == "train"
        tf = build_transforms(image_size, mean, std, is_train, crop_head=crop_head, style_aug=style_aug)
        loaders[split] = DataLoader(
            MRIDataset(df[df["split"] == split], raw_root, tf),
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
        )
    weights = class_weights(train_df, len(stats["classes"]))
    return loaders, stats["classes"], weights, spec


def split_loader(splits_dir: Path, raw_root: Path, split: str, transform, batch_size: int = 64,
                 num_workers: int = 0) -> DataLoader:
    """Ordered, un-augmented loader for one split (evaluation)."""
    df = pd.read_csv(Path(splits_dir) / "splits.csv")
    return DataLoader(MRIDataset(df[df["split"] == split], raw_root, transform),
                      batch_size=batch_size, shuffle=False, num_workers=num_workers)
