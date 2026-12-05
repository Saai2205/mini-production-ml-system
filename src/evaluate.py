"""Metrics, threshold selection, confusion matrix and PR curves."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from src.data_pipeline import DATA_PATH, ROOT, clean, load_data, split

ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"


def best_f1_threshold(y_true, prob) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
    return float(thresholds[np.argmax(f1)])


def compute_metrics(y_true, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def save_plots(y_true, prob, threshold: float, out_dir: Path = REPORTS) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, (prob >= threshold).astype(int), labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Fraud"]).plot(
        cmap="Blues", values_format="d")
    plt.title(f"Test confusion matrix (threshold {threshold:.4f})")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=200)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_true, prob)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label=f"AP = {average_precision_score(y_true, prob):.4f}")
    plt.axhline(np.mean(y_true), linestyle="--", label="Fraud prevalence")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Test precision-recall curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curve.png", dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the saved model on the test split.")
    parser.add_argument("--data", default=str(DATA_PATH))
    args = parser.parse_args()
    bundle = joblib.load(ARTIFACTS / "model.joblib")
    X_test, y_test = split(clean(load_data(args.data)))["test"]
    prob = bundle["pipeline"].predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, prob, bundle["threshold"])
    save_plots(y_test, prob, bundle["threshold"])
    (REPORTS / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
