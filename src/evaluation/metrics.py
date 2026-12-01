"""Metrics computed by hand from a confusion matrix, so nothing is a black box.

Rows of the confusion matrix are the true class, columns the predicted class.
For class k:
    TP = cm[k, k]
    FN = row k total - TP        (a real k we called something else)
    FP = column k total - TP     (something else we called k)
    TN = everything else
"""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def classification_metrics(cm: np.ndarray, classes: list[str]) -> dict:
    tp = np.diag(cm).astype(float)
    fn = cm.sum(axis=1) - tp
    fp = cm.sum(axis=0) - tp
    tn = cm.sum() - tp - fn - fp

    def safe(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

    precision = safe(tp, tp + fp)
    recall = safe(tp, tp + fn)          # sensitivity
    specificity = safe(tn, tn + fp)
    f1 = safe(2 * precision * recall, precision + recall)

    out = {
        "accuracy": float(tp.sum() / cm.sum()) if cm.sum() else 0.0,
        "macro_f1": float(f1.mean()),
        "per_class": {
            c: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "specificity": float(specificity[i]),
                "f1": float(f1[i]),
                "support": int(cm[i].sum()),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix": cm.tolist(),
    }
    # Detection view: collapse the three tumour types into "tumour".
    # Missing a tumour (tumour -> no_tumor) is a different, worse error than
    # confusing two tumour types, so report it on its own.
    if "no_tumor" in classes:
        nt = classes.index("no_tumor")
        tumour = [i for i in range(len(classes)) if i != nt]
        missed = cm[np.ix_(tumour, [nt])].sum()
        total_tumour = cm[tumour].sum()
        out["tumour_detection_sensitivity"] = float(1 - missed / total_tumour) if total_tumour else 0.0
    return out
