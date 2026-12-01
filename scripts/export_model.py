"""Export a training checkpoint as a deployable model: slim weights + model card.

    python scripts/export_model.py --checkpoint experiments/kaggle_vanilla_cnn_224/best.pt \
        --splits data/splits/kaggle --name custom_cnn_v1 \
        --metrics reports/custom_cnn_v1/metrics.json --shortcut reports/custom_cnn_v1/shortcut.json \
        --report reports/custom_cnn_v1/README.md

Writes models/<name>/model.pt (weights, classes, preprocessing spec only: no
optimizer state, no local paths) and models/<name>/model_card.json, which the
API serves at /model and uses to attach reliability warnings to predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import load_stats  # noqa: E402
from src.evaluation.evaluate import load_model  # noqa: E402

DISCLAIMER = ("Research and educational prototype. Not a medical device, not clinically validated, "
              "and must not be used to diagnose, triage or treat anyone.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--metrics", type=Path, help="metrics.json from evaluate.py (validation)")
    ap.add_argument("--shortcut", type=Path, help="shortcut.json from shortcut_analysis.py")
    ap.add_argument("--report", type=Path, help="Report this model is described in (repo-relative)")
    ap.add_argument("--out-root", type=Path, default=ROOT / "models")
    args = ap.parse_args()

    stats = load_stats(args.splits)
    model, spec = load_model(args.checkpoint, "cpu", fallback_stats=stats)
    spec = {k: v for k, v in spec.items() if k in ("image_size", "mean", "std", "crop_head", "style_aug_in_training")}
    classes = stats["classes"]

    out = args.out_root / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "classes": classes, "preprocess": spec,
                "architecture": "BrainTumorCNN", "args": {"dropout": 0.3}}, out / "model.pt")

    card = {
        "name": args.name,
        "exported": date.today().isoformat(),
        "architecture": "BrainTumorCNN (4 conv blocks, from scratch)",
        "parameters": sum(p.numel() for p in model.parameters()),
        "classes": classes,
        "input": f"grayscale MRI slice, resized to {spec['image_size']}x{spec['image_size']}"
                 + (", cropped to the head first" if spec.get("crop_head") else ""),
        "preprocess": spec,
        "training_data": "Kaggle 'Brain Tumor MRI Dataset' v2 (Masoud Nickparvar, CC BY 4.0), cleaned and "
                         "leakage-aware split; see reports/kaggle_v2_audit/",
        "intended_use": "Teaching and research on CNNs for MRI classification.",
        "disclaimer": DISCLAIMER,
        "report": args.report.as_posix() if args.report else None,
    }
    if args.metrics:
        m = json.loads(args.metrics.read_text())
        card["validation"] = {
            "n": m.get("n"), "accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4),
            "tumour_detection_sensitivity": round(m.get("tumour_detection_sensitivity", float("nan")), 4),
            "per_class_recall": {c: round(v["recall"], 4) for c, v in m["per_class"].items()},
        }
    if args.shortcut:
        s = json.loads(args.shortcut.read_text())["stratified"]
        card["reliability_by_input_size"] = {
            group: {
                "tumour_images": v["tumours"],
                "tumours_missed": v["missed_as_no_tumour"],
                "miss_rate": round(v["missed_as_no_tumour"] / v["tumours"], 4) if v["tumours"] else None,
            }
            for group, v in s.items()
        }
        other = card["reliability_by_input_size"].get("other size")
        if other and other["miss_rate"] and other["miss_rate"] > 0.05:
            card["known_limitations"] = [
                f"On validation images not sized 512x512 the model called {other['tumours_missed']} of "
                f"{other['tumour_images']} tumours 'no tumour' ({other['miss_rate']:.0%}). It partly learned the "
                "image source (no-tumour training images were almost all small Br35H images) rather than the tumour.",
                "Trained and validated on one public dataset only; no external validation.",
            ]
    (out / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    size_kb = (out / "model.pt").stat().st_size // 1024
    print(f"wrote {out / 'model.pt'} ({size_kb} KB) and model_card.json")


if __name__ == "__main__":
    main()
