import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_curve

from config import config as C

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#6b7280", "#2563eb", "#16a34a", "#d97706", "#7c3aed"]


def _save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIGURES / name)
    plt.close(fig)


def plot_class_distribution(df: pd.DataFrame):
    counts = df[C.TARGET].map({0: "No Churn", 1: "Churn"}).value_counts()
    fig, ax = plt.subplots(figsize=(4.5, 3.3))
    ax.bar(counts.index, counts.values, color=[COLORS[1], "#dc2626"][: len(counts)])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v} ({v / counts.sum():.1%})", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Customers")
    ax.set_title("Class distribution")
    _save(fig, "class_distribution.png")


def plot_confusion(cm: dict, title: str):
    m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks([0, 1], ["No Churn", "Churn"])
    ax.set_yticks([0, 1], ["No Churn", "Churn"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_title(title, fontsize=9)
    _save(fig, "confusion_matrix.png")


def plot_roc(curves: dict):
    fig, ax = plt.subplots(figsize=(4.8, 4))
    for (name, (y, p)), col in zip(curves.items(), COLORS):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=name, color=col)
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    ax.legend(fontsize=7)
    _save(fig, "roc_curve.png")


def plot_pr(curves: dict, prevalence: float):
    fig, ax = plt.subplots(figsize=(4.8, 4))
    for (name, (y, p)), col in zip(curves.items(), COLORS):
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, label=name, color=col)
    ax.axhline(prevalence, color="k", ls=":", lw=1, label=f"No-skill ({prevalence:.2f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve (test set)")
    ax.legend(fontsize=7)
    _save(fig, "pr_curve.png")


def permutation_importances(pipe, X: pd.DataFrame, y, n_repeats: int = 5) -> pd.DataFrame:
    r = permutation_importance(pipe, X, y, scoring="average_precision", n_repeats=n_repeats,
                               random_state=C.SEED, n_jobs=1)
    return (pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def plot_importance(imp: pd.DataFrame, top: int = 12):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.barh(d.feature, d.importance, xerr=d["std"], color=COLORS[1])
    ax.set_xlabel("Drop in PR-AUC when permuted (validation set)")
    ax.set_title("Permutation feature importance")
    _save(fig, "feature_importance.png")


def plot_model_comparison(table: pd.DataFrame):
    cols = ["pr_auc", "roc_auc", "f1_macro", "recall"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    w = 0.8 / len(table)
    x = np.arange(len(cols))
    for i, (name, row) in enumerate(table.iterrows()):
        ax.bar(x + i * w, [row[c] for c in cols], w, label=name, color=COLORS[i % len(COLORS)])
    ax.set_xticks(x + w * (len(table) - 1) / 2, ["PR-AUC", "ROC-AUC", "F1-macro", "Recall"])
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison (validation set, tuned threshold)")
    ax.legend(fontsize=7)
    _save(fig, "model_comparison.png")


if __name__ == "__main__":
    import joblib

    from src.data_pipeline import load_split
    from src.metrics import compute_metrics
    from src.utils import load_json, save_json

    pipe = joblib.load(C.ARTIFACTS / "model.joblib")
    thr = load_json(C.ARTIFACTS / "threshold.json")["threshold"]
    te = load_split("test")
    m = compute_metrics(te[C.TARGET].values, pipe.predict_proba(te[C.FEATURES])[:, 1], thr)
    save_json(m, C.METRICS_DIR / "test_metrics_reevaluated.json")
    print({k: round(v, 4) for k, v in m.items() if isinstance(v, float)})
