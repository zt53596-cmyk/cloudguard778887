"""Train the model, evaluate it honestly, and save model.joblib + metadata.json.

Run from the ml/ folder:
    python -m src.train --data ..\\data\\ai4i2020.csv
"""
import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.config import DEFAULT_SEED, DEFAULT_THRESHOLD, FEATURE_COLUMNS, NUMERIC_FEATURES
from src.data import load_dataset
from src.pipeline import build_pipeline

log = logging.getLogger("train")

DISCLAIMER = (
    "Educational demo trained on the synthetic UCI AI4I 2020 dataset. "
    "Not validated for real industrial use. No advance-warning period is claimed."
)


def run_training(data_path, output_dir, seed=DEFAULT_SEED, threshold=DEFAULT_THRESHOLD):
    X, y = load_dataset(data_path)
    log.info("Loaded %d rows, %d failures (%.2f%%)", len(y), y.sum(), 100 * y.mean())

    # stratify=y keeps the same failure share in train and test (important when rare).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    # Cross-validation on the TRAIN part only: average precision suits rare classes.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(
        build_pipeline(seed), X_train, y_train, cv=folds, scoring="average_precision"
    )

    pipeline = build_pipeline(seed)
    pipeline.fit(X_train, y_train)

    # Final check on data the model never saw.
    probability = pipeline.predict_proba(X_test)[:, 1]
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
    metrics = {
        "threshold": threshold,
        "test_rows": int(len(y_test)),
        "test_failures": int(y_test.sum()),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, probability)),
        "roc_auc": float(roc_auc_score(y_test, probability)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "cv_pr_auc_mean": float(cv_scores.mean()),
        "cv_pr_auc_std": float(cv_scores.std()),
    }

    ranges = {
        col: {"min": float(X_train[col].min()), "max": float(X_train[col].max())}
        for col in NUMERIC_FEATURES
    }
    now = datetime.now(timezone.utc)
    metadata = {
        "model_version": "ai4i-rf-" + now.strftime("%Y%m%d-%H%M%S"),
        "trained_at": now.isoformat(),
        "sklearn_version": sklearn.__version__,
        "features": FEATURE_COLUMNS,
        "feature_ranges": ranges,
        "metrics": metrics,
        "disclaimer": DISCLAIMER,
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out / "model.joblib")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log.info("Saved model to %s", out / "model.joblib")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the CloudGuard AI model.")
    parser.add_argument("--data", default="../data/ai4i2020.csv", help="path to the CSV")
    parser.add_argument("--output-dir", default="models", help="where to save the model")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    metadata = run_training(args.data, args.output_dir, args.seed, args.threshold)

    m = metadata["metrics"]
    print("\nModel version:", metadata["model_version"])
    print(f"Test precision {m['precision']:.3f} | recall {m['recall']:.3f} | f1 {m['f1']:.3f}")
    print(f"Test PR-AUC {m['pr_auc']:.3f} | ROC-AUC {m['roc_auc']:.3f}")
    print("Confusion matrix:", m["confusion_matrix"])
    print(f"CV PR-AUC {m['cv_pr_auc_mean']:.3f} +/- {m['cv_pr_auc_std']:.3f}")
    print("\nReminder:", metadata["disclaimer"])


if __name__ == "__main__":
    main()
