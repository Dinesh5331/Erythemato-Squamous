"""Train, compare and select a model: dataset -> results.

Models are chosen by cross-validation on the training split only. The test split
is scored once, for the selected model, and must pass the quality gate.

    python -m src.train
"""
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data import CLASSES, FEATURES, ROOT, SEED, load_raw, split
from src.features import CorrelationFilter

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MIN_TEST_F1 = 0.90

# Hyperparameters found by the grid searches in the exploratory notebooks.
CANDIDATES = {
    "logistic_regression": LogisticRegression(C=1, max_iter=5000, random_state=SEED),
    "knn": KNeighborsClassifier(n_neighbors=3, p=1),
    "decision_tree": DecisionTreeClassifier(
        criterion="entropy", max_depth=8, min_samples_split=10, random_state=SEED),
    "random_forest": RandomForestClassifier(n_estimators=400, random_state=SEED),
    "svm": SVC(C=10, kernel="linear", probability=True, random_state=SEED),
}


def build_pipeline(model) -> Pipeline:
    # SMOTE sits inside the pipeline so synthetic rows never reach a validation fold.
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", CorrelationFilter(0.9)),
        ("scale", StandardScaler()),
        ("smote", SMOTE(random_state=SEED)),
        ("model", model),
    ])


def main() -> int:
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = split(load_raw())

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"))
    mlflow.set_experiment("erythemato-squamous")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name, model in CANDIDATES.items():
        scores = cross_validate(build_pipeline(model), X_train, y_train, cv=cv,
                                scoring=["accuracy", "f1_macro"])
        results[name] = {
            "cv_accuracy": float(scores["test_accuracy"].mean()),
            "cv_f1_macro": float(scores["test_f1_macro"].mean()),
            "cv_f1_std": float(scores["test_f1_macro"].std()),
        }
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name, **model.get_params()})
            mlflow.log_metrics(results[name])

    best = max(results, key=lambda n: results[n]["cv_f1_macro"])
    pipeline = build_pipeline(CANDIDATES[best]).fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    test = {
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_f1_macro": float(f1_score(y_test, pred, average="macro")),
        "test_roc_auc_ovr": float(roc_auc_score(
            y_test, pipeline.predict_proba(X_test), multi_class="ovr")),
    }
    dropped = [f for i, f in enumerate(FEATURES) if i not in pipeline["select"].keep_]
    metadata = {
        "model": best,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": os.getenv("GIT_SHA", "local"),
        "sklearn_version": sklearn.__version__,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "dropped_features": dropped,
        **test,
    }

    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=list(CLASSES.values()),
        xticks_rotation=45, cmap="Blues")
    plt.title(f"Test confusion matrix: {best}")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=120)
    plt.close()

    (REPORT_DIR / "metrics.json").write_text(json.dumps(
        {"selected": metadata, "candidates": results}, indent=2))
    (REPORT_DIR / "classification_report.txt").write_text(classification_report(
        y_test, pred, target_names=list(CLASSES.values()), digits=3))

    with mlflow.start_run(run_name=f"selected-{best}"):
        mlflow.log_params({"model": best})
        mlflow.log_metrics(test)
        mlflow.log_artifacts(str(REPORT_DIR))

    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["cv_f1_macro"]):
        print(f"{name:22s} cv_f1={r['cv_f1_macro']:.4f} +/- {r['cv_f1_std']:.4f}")
    print(f"selected: {best}  {test}")

    if test["test_f1_macro"] < MIN_TEST_F1:
        print(f"QUALITY GATE FAILED: test_f1_macro < {MIN_TEST_F1}", file=sys.stderr)
        return 1
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, MODEL_DIR / "model.joblib")
    return 0


if __name__ == "__main__":
    sys.exit(main())
