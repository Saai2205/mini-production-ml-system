"""Fit baseline and candidate models, pick the threshold on validation, export artifacts."""
import argparse
import json
from datetime import datetime, timezone

import joblib
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.data_pipeline import DATA_PATH, FEATURES, SEED, clean, load_data, split
from src.evaluate import ARTIFACTS, REPORTS, best_f1_threshold, compute_metrics


def make_pipeline(model) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def candidates() -> dict:
    return {
        "logistic_regression": make_pipeline(LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED)),
        "random_forest": make_pipeline(RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        "gradient_boosting": make_pipeline(GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, subsample=0.8,
            random_state=SEED)),
    }


def tune_random_forest(X, y) -> Pipeline:
    search = RandomizedSearchCV(
        make_pipeline(RandomForestClassifier(
            class_weight="balanced", random_state=SEED, n_jobs=-1)),
        {"model__n_estimators": [50, 100, 150], "model__max_depth": [5, 10, 15],
         "model__min_samples_split": [2, 5], "model__min_samples_leaf": [1, 2],
         "model__max_features": ["sqrt"]},
        n_iter=4, cv=2, scoring="average_precision", random_state=SEED)
    search.fit(X, y)
    print("Best parameters:", search.best_params_)
    return search.best_estimator_


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export the fraud model.")
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--tune", action="store_true", help="also tune the Random Forest")
    args = parser.parse_args()

    parts = split(clean(load_data(args.data)))
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = (
        parts["train"], parts["val"], parts["test"])

    fitted, results = {}, {}
    for name, pipe in candidates().items():
        params = {}
        if name == "gradient_boosting":
            params["model__sample_weight"] = compute_sample_weight("balanced", y_train)
        fitted[name] = pipe.fit(X_train, y_train, **params)
    if args.tune:
        fitted["random_forest_tuned"] = tune_random_forest(X_train, y_train)

    for name, pipe in fitted.items():
        prob = pipe.predict_proba(X_val)[:, 1]
        results[name] = {
            "default": compute_metrics(y_val, prob, 0.5),
            "optimised": compute_metrics(y_val, prob, best_f1_threshold(y_val, prob)),
        }
        m = results[name]["optimised"]
        print(f"{name:22s} val PR-AUC={m['pr_auc']:.4f} F1={m['f1']:.4f} "
              f"threshold={m['threshold']:.4f}")

    # Select on validation F1 at each model's optimised threshold; test data is not used.
    best = max(results, key=lambda n: results[n]["optimised"]["f1"])
    threshold = results[best]["optimised"]["threshold"]
    pipeline = fitted[best]
    test = compute_metrics(y_test, pipeline.predict_proba(X_test)[:, 1], threshold)

    ARTIFACTS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    joblib.dump({"pipeline": pipeline, "threshold": threshold, "features": FEATURES,
                 "model_name": best, "version": version,
                 "sklearn_version": sklearn.__version__,
                 "amount_p99": float(X_train["Amount"].quantile(0.99))},
                ARTIFACTS / "model.joblib", compress=3)
    joblib.dump(pipeline.named_steps["scaler"], ARTIFACTS / "scaler.joblib")
    (REPORTS / "training_metrics.json").write_text(json.dumps(
        {"selected_model": best, "version": version, "validation": results, "test": test},
        indent=2))
    print(f"\nSelected: {best} (threshold {threshold:.4f})")
    print(f"Test precision={test['precision']:.4f} recall={test['recall']:.4f} "
          f"F1={test['f1']:.4f} PR-AUC={test['pr_auc']:.4f}")


if __name__ == "__main__":
    main()
