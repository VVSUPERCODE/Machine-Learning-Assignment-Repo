import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

from config import config as C


def recall_at_precision(y, proba, min_precision: float = C.TARGET_PRECISION):
    p, r, t = precision_recall_curve(y, proba)
    ok = p[:-1] >= min_precision
    if not ok.any():
        return {"min_precision": min_precision, "recall": 0.0, "threshold": None}
    i = np.argmax(np.where(ok, r[:-1], -1))
    return {"min_precision": min_precision, "recall": float(r[i]), "threshold": float(t[i])}


def tune_threshold(y, proba) -> tuple[float, float]:
    """Pick threshold maximizing F1-macro on VALIDATION data only."""
    grid = np.unique(np.concatenate([np.linspace(0.05, 0.95, 91), np.quantile(proba, np.linspace(0.05, 0.95, 91))]))
    scores = [f1_score(y, (proba >= t).astype(int), average="macro") for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])


def compute_metrics(y, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro"),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "recall_at_precision": recall_at_precision(y, proba),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": classification_report(y, pred, target_names=["No Churn", "Churn"],
                                                       output_dict=True, zero_division=0),
        "n": int(len(y)), "positive_rate": float(np.mean(y)),
    }
