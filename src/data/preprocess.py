"""Preprocessing that removes source cues (see reports/custom_cnn_v1/).

CropToHead
    Crops to the largest bright region (the head) and pads to a square on
    black. Different sources frame the head differently: tight crops, wide
    borders, corner markers, non-square sizes. After this, every image is
    "head filling a square frame", so framing can no longer predict the label.

RandomAcquisitionStyle  (training only)
    Randomly shrinks, blurs and JPEG-recompresses an image before it is resized
    to the network's input. Sharpness, resampling artefacts and compression
    differ by source; randomising them on every image makes them useless as
    a cue, so the network has to use anatomy.
"""
from __future__ import annotations

import io
import random

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage


def head_bbox(gray: np.ndarray, rel_threshold: float = 0.1) -> tuple[int, int, int, int] | None:
    """Bounding box (x0, y0, x1, y1) of the largest connected bright region.

    The light blur stops speckle noise from forming the threshold; taking the
    largest component ignores corner text, rulers and scanner markers.
    """
    smooth = ndimage.uniform_filter(gray.astype(np.float32), size=5)
    if smooth.max() <= 0:
        return None
    mask = smooth > rel_threshold * smooth.max()
    labels, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
    ys, xs = np.nonzero(labels == int(np.argmax(sizes)) + 1)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


class CropToHead:
    def __init__(self, margin: float = 0.03, min_fraction: float = 0.2):
        self.margin = margin
        self.min_fraction = min_fraction  # don't trust a "head" smaller than this share of the image side

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.convert("L")
        a = np.asarray(img)
        bb = head_bbox(a)
        if bb is None:
            return img
        x0, y0, x1, y1 = bb
        w, h = x1 - x0, y1 - y0
        if max(w, h) < self.min_fraction * max(img.size):
            return img  # thresholding failed (e.g. very dark image): leave it alone
        m = int(round(self.margin * max(w, h)))
        x0, y0 = max(0, x0 - m), max(0, y0 - m)
        x1, y1 = min(img.width, x1 + m), min(img.height, y1 + m)
        crop = img.crop((x0, y0, x1, y1))
        side = max(crop.size)
        square = Image.new("L", (side, side), 0)
        square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
        return square

    def __repr__(self) -> str:
        return f"CropToHead(margin={self.margin})"


class RandomAcquisitionStyle:
    def __init__(self, p: float = 0.8, min_side: int = 150, max_side: int = 400,
                 p_downscale: float = 0.7, p_blur: float = 0.3, p_jpeg: float = 0.5,
                 jpeg_quality: tuple[int, int] = (30, 90)):
        self.p, self.min_side, self.max_side = p, min_side, max_side
        self.p_downscale, self.p_blur, self.p_jpeg = p_downscale, p_blur, p_jpeg
        self.jpeg_quality = jpeg_quality

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        img = img.convert("L")
        if random.random() < self.p_downscale:
            target = random.randint(self.min_side, self.max_side)
            if max(img.size) > target:
                s = target / max(img.size)
                img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))),
                                 random.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC,
                                                Image.Resampling.LANCZOS]))
        if random.random() < self.p_blur:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))
        if random.random() < self.p_jpeg:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=random.randint(*self.jpeg_quality))
            buf.seek(0)
            img = Image.open(buf).convert("L")
        return img

    def __repr__(self) -> str:
        return f"RandomAcquisitionStyle(p={self.p}, side={self.min_side}-{self.max_side})"
