"""Single-image inference used by the API: prediction, warnings, optional Grad-CAM.

Everything the model needs to see an image the way it was trained (size,
normalisation, head cropping) comes from the exported model's preprocessing
spec, and every reliability warning comes from its model card. Nothing here is
specific to one model version: point it at another models/<name>/ directory.
"""
from __future__ import annotations

import base64
import io
import json
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.dataset import display_image, eval_transform
from src.evaluation.evaluate import load_model
from src.explainability.gradcam import GradCAM, last_conv_relu, overlay

MIN_SIDE = 64


class InputError(ValueError):
    """The upload is an image, but not one we should run the model on."""


def _is_colour(img: Image.Image) -> bool:
    if img.mode not in ("RGB", "RGBA", "P"):
        return False
    a = np.asarray(img.convert("RGB").resize((128, 128)), dtype=np.int16)
    return float(np.abs(a - a.mean(axis=2, keepdims=True)).mean()) > 6.0  # mean chroma, 0-255 scale


class Predictor:
    def __init__(self, model_dir: Path, device: str = "cpu"):
        model_dir = Path(model_dir)
        self.card = json.loads((model_dir / "model_card.json").read_text(encoding="utf-8"))
        self.model, self.spec = load_model(model_dir / "model.pt", torch.device(device))
        self.classes: list[str] = self.card["classes"]
        self.transform = eval_transform(self.spec)
        self.device = torch.device(device)
        self._gradcam = GradCAM(self.model, last_conv_relu(self.model))
        # Grad-CAM keeps per-call state on the instance; serialise requests through the model.
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.card["name"]

    def _warnings(self, img: Image.Image) -> list[str]:
        out = []
        groups = self.card.get("reliability_by_input_size", {})
        other = groups.get("other size")
        if img.size != (512, 512) and other and other.get("miss_rate") and other["miss_rate"] > 0.05:
            out.append(
                f"This image is {img.width}x{img.height}. On validation images not sized 512x512 this model "
                f"missed {other['tumours_missed']} of {other['tumour_images']} tumours ({other['miss_rate']:.0%}). "
                "Treat a 'no tumour' result here as especially unreliable."
            )
        if _is_colour(img):
            out.append("This is a colour image. The model was trained on grayscale MRI slices only; "
                       "results on photos, screenshots or annotated images are meaningless.")
        return out

    def predict(self, img: Image.Image, explain: bool = False) -> dict:
        if min(img.size) < MIN_SIDE:
            raise InputError(f"Image is {img.width}x{img.height}; at least {MIN_SIDE}px per side is required.")
        warnings = self._warnings(img)
        gray = img.convert("L")
        x = self.transform(gray)[None].to(self.device)

        with self._lock:
            if explain:
                cam, idx, probs = self._gradcam(x)  # explains the predicted class
            else:
                with torch.no_grad():
                    probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
                idx = int(probs.argmax())

        probs = {c: float(p) for c, p in zip(self.classes, probs)}
        result = {
            "model": self.name,
            "prediction": self.classes[idx],
            "confidence": probs[self.classes[idx]],
            "probabilities": probs,
            "tumour_probability": 1.0 - probs.get("no_tumor", 0.0),
            "input": {"width": img.width, "height": img.height, "mode": img.mode},
            "warnings": warnings,
            "disclaimer": self.card["disclaimer"],
        }
        if explain:
            heat = overlay(display_image(gray, self.spec), cam)
            buf = io.BytesIO()
            Image.fromarray((heat * 255).astype(np.uint8)).save(buf, format="PNG")
            result["gradcam"] = {
                "explained_class": self.classes[idx],
                "png_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
                "note": "Highlights the regions that most increased the predicted class's score. "
                        "It shows where the evidence is, not that the model 'understands' it.",
            }
        return result
