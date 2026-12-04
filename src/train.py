import platform

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from config import config as C
from src import evaluate as E
from src.data_pipeline import load_split, prepare
from src.metrics import compute_metrics, tune_threshold
from src.preprocessing import build_preprocessor, coerce_features
from src.utils import get_logger, save_json, utc_now

log = get_logger("train")

CANDIDATES = {
    "Dummy (prior)": [("default", lambda: DummyClassifier(strategy="prior"))],
    "Logistic Regression": [
        (f"C={c}", lambda c=c: LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=C.SEED))
        for c in (0.1, 1.0)],
    "HistGradientBoosting": [
        (f"lr={lr},depth={d}", lambda lr=lr, d=d: HistGradientBoostingClassifier(
            learning_rate=lr, max_depth=d, max_iter=200, class_weight="balanced", random_state=C.SEED))
        for lr in (0.03, 0.1) for d in (3, 5)],
    "Random Forest": [
        (f"leaf={leaf}", lambda leaf=leaf: RandomForestClassifier(
            n_estimators=300, min_samples_leaf=leaf, class_weight="balanced_subsample",
            n_jobs=-1, random_state=C.SEED))
        for leaf in (5, 15)],
}


def make_pipeline(clf) -> Pipeline:
    return Pipeline([("coerce", FunctionTransformer(coerce_features)),
                     ("preprocess", build_preprocessor()), ("clf", clf)])


def main(refresh_data: bool = False) -> dict:
    if refresh_data or not (C.DATA_PROCESSED / "train.csv").exists():
        prepare()
    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    Xtr, ytr = tr[C.FEATURES], tr[C.TARGET].values
    Xva, yva = va[C.FEATURES], va[C.TARGET].values
    Xte, yte = te[C.FEATURES], te[C.TARGET].values

    best_per_family, val_rows = {}, {}
    for family, configs in CANDIDATES.items():
        best = None
        for label, factory in configs:
            pipe = make_pipeline(factory()).fit(Xtr, ytr)  # preprocessing fitted on TRAIN only
            p = pipe.predict_proba(Xva)[:, 1]
            thr, _ = tune_threshold(yva, p)  # threshold tuned on VALIDATION only
            m = compute_metrics(yva, p, thr)
            log.info("%-22s %-18s val PR-AUC=%.4f F1-macro=%.4f", family, label, m["pr_auc"], m["f1_macro"])
            if best is None or m["pr_auc"] > best["m"]["pr_auc"]:
                best = {"pipe": pipe, "m": m, "thr": thr, "label": label}
        best_per_family[family] = best
        val_rows[family] = {**{k: v for k, v in best["m"].items() if isinstance(v, float)}, "config": best["label"]}

    selected = max(best_per_family, key=lambda k: best_per_family[k]["m"]["pr_auc"])
    sel = best_per_family[selected]
    log.info("SELECTED (by validation PR-AUC): %s [%s] threshold=%.3f", selected, sel["label"], sel["thr"])

    # Test set: touched once, after selection, for reporting only.
    test_metrics, curves = {}, {}
    for family, b in best_per_family.items():
        p = b["pipe"].predict_proba(Xte)[:, 1]
        test_metrics[family] = compute_metrics(yte, p, b["thr"])
        curves[family] = (yte, p)
    sel_test = test_metrics[selected]
    log.info("TEST (%s): PR-AUC=%.4f ROC-AUC=%.4f F1-macro=%.4f recall=%.4f precision=%.4f acc=%.4f",
             selected, sel_test["pr_auc"], sel_test["roc_auc"], sel_test["f1_macro"], sel_test["recall"],
             sel_test["precision"], sel_test["accuracy"])

    # Figures
    full = pd.concat([tr, va, te])
    E.plot_class_distribution(full)
    E.plot_confusion(sel_test["confusion_matrix"], f"{selected} - test set (thr={sel['thr']:.2f})")
    keep = ["Dummy (prior)", "Logistic Regression", selected] if selected != "Logistic Regression" \
        else ["Dummy (prior)", "Logistic Regression"]
    E.plot_roc({k: curves[k] for k in keep})
    E.plot_pr({k: curves[k] for k in keep}, float(yte.mean()))
    imp = E.permutation_importances(sel["pipe"], Xva, yva)
    E.plot_importance(imp)
    E.plot_model_comparison(pd.DataFrame(val_rows).T.drop(columns="config").astype(float))
    save_json(imp.to_dict(orient="records"), C.METRICS_DIR / "feature_importance.json")

    # Serialization
    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(sel["pipe"], C.ARTIFACTS / "model.joblib")
    joblib.dump(sel["pipe"][:-1], C.ARTIFACTS / "preprocessor.joblib")
    save_json({"numeric": C.NUMERIC_FEATURES, "categorical": C.CATEGORICAL_FEATURES, "all": C.FEATURES},
              C.ARTIFACTS / "feature_columns.json")
    save_json({"threshold": sel["thr"], "selection_metric": "f1_macro (validation)",
               "risk_low_max": C.RISK_LOW_MAX, "risk_rule": "Low<risk_low_max<=Medium<threshold<=High"},
              C.ARTIFACTS / "threshold.json")
    meta = {
        "model_name": selected, "model_version": C.MODEL_VERSION, "trained_at": utc_now(),
        "selected_config": sel["label"], "target": C.TARGET, "features": C.FEATURES,
        "dataset": {"name": "IBM Telco Customer Churn", "train_rows": len(tr), "val_rows": len(va),
                    "test_rows": len(te), "train_churn_rate": float(ytr.mean())},
        "training_config": {"seed": C.SEED, "split": "stratified 70/15/15", "selection_metric": "validation PR-AUC",
                            "imbalance_handling": "class_weight + validation-tuned threshold",
                            "candidates": {k: [c[0] for c in v] for k, v in CANDIDATES.items()}},
        "threshold": sel["thr"],
        "validation_metrics": {k: v for k, v in sel["m"].items() if k != "classification_report"},
        "test_metrics": {k: v for k, v in sel_test.items() if k != "classification_report"},
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }
    save_json(meta, C.ARTIFACTS / "metadata.json")
    save_json({"selected_model": selected, "validation": val_rows,
               "test_post_selection": {k: {kk: vv for kk, vv in v.items() if kk != "classification_report"}
                                       for k, v in test_metrics.items()},
               "selected_classification_report_test": sel_test["classification_report"]},
              C.REPORTS / "evaluation_report.json")
    save_json(val_rows, C.METRICS_DIR / "validation_comparison.json")
    save_json(test_metrics, C.METRICS_DIR / "test_metrics.json")
    log.info("Artifacts saved to %s", C.ARTIFACTS)
    return meta


if __name__ == "__main__":
    main()
