import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, root_mean_squared_error)
from sklearn.model_selection import (KFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

import config
from app import app
from ml.features import (FEATURE_COLUMNS, TARGET_COLUMN, DAY_NAMES,
                         build_preprocessor, encoded_column_names,
                         load_training_frame)
from models import NoiseRecord

MINIMUM_READINGS = 50


def candidate_models():
    return [
        ("Dummy (mean)", DummyRegressor(strategy="mean")),
        ("Linear Regression", LinearRegression()),
        ("Decision Tree", DecisionTreeRegressor(random_state=config.RANDOM_STATE)),
        ("Random Forest", RandomForestRegressor(random_state=config.RANDOM_STATE)),
    ]


def score(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": float(mean_squared_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def evaluate(name, estimator, X_train, X_test, y_train, y_test):
    pipeline = Pipeline([
        ("encode", build_preprocessor()),
        ("model", estimator),
    ])

    folds = KFold(n_splits=config.CV_FOLDS, shuffle=True,
                  random_state=config.RANDOM_STATE)

    cross_validated = cross_validate(
        pipeline, X_train, y_train, cv=folds,
        scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"],
    )

    pipeline.fit(X_train, y_train)

    return pipeline, {
        "name": name,
        "cv": {
            "mae": float(-cross_validated["test_neg_mean_absolute_error"].mean()),
            "rmse": float(-cross_validated["test_neg_root_mean_squared_error"].mean()),
            "rmse_spread": float(cross_validated["test_neg_root_mean_squared_error"].std()),
            "r2": float(cross_validated["test_r2"].mean()),
        },
        "train": score(y_train, pipeline.predict(X_train)),
        "test": score(y_test, pipeline.predict(X_test)),
    }


def draw_actual_vs_predicted(actual, predicted, model_name, test_scores):
    figure, axes = plt.subplots(figsize=(6.5, 6.5))

    axes.scatter(actual, predicted, s=10, alpha=0.3, color="#1f5f8b",
                 edgecolors="none", label="held-back readings")

    low = min(actual.min(), predicted.min()) - 2
    high = max(actual.max(), predicted.max()) + 2
    axes.plot([low, high], [low, high], color="#97231f", linewidth=1.2,
              label="perfect prediction")

    axes.set_xlim(low, high)
    axes.set_ylim(low, high)
    axes.set_aspect("equal")
    axes.set_xlabel("Actual noise level (dB)")
    axes.set_ylabel("Predicted noise level (dB)")
    axes.set_title(f"{model_name}: predictions against reality\n"
                   f"{len(actual)} readings held back from training")
    axes.grid(True, linewidth=0.4, alpha=0.4)
    axes.legend(loc="upper left", framealpha=0.9)

    axes.text(0.97, 0.05,
              f"MAE  {test_scores['mae']:.2f} dB\n"
              f"RMSE {test_scores['rmse']:.2f} dB\n"
              f"R²   {test_scores['r2']:.3f}",
              transform=axes.transAxes, ha="right", va="bottom",
              family="monospace", fontsize=9,
              bbox={"facecolor": "#f5f7f9", "edgecolor": "#d5dde5"})

    figure.tight_layout()
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    output = config.CHARTS_DIR / "actual_vs_predicted.png"
    figure.savefig(output, dpi=110)
    plt.close(figure)
    return output


def print_comparison(results, best_name):
    print(f"  {'model':<18} {'CV RMSE':>9} {'test MAE':>9} {'test MSE':>9} "
          f"{'test RMSE':>10} {'test R2':>9} {'train RMSE':>11}")
    print(f"  {'-' * 18} {'-' * 9} {'-' * 9} {'-' * 9} {'-' * 10} {'-' * 9} {'-' * 11}")

    for result in results:
        marker = "  <-- best" if result["name"] == best_name else ""
        print(f"  {result['name']:<18} "
              f"{result['cv']['rmse']:>9.3f} "
              f"{result['test']['mae']:>9.3f} "
              f"{result['test']['mse']:>9.3f} "
              f"{result['test']['rmse']:>10.3f} "
              f"{result['test']['r2']:>9.3f} "
              f"{result['train']['rmse']:>11.3f}"
              f"{marker}")


def main():
    with app.app_context():
        stored = NoiseRecord.query.count()
        frame = load_training_frame()

    if stored == 0:
        print("There are no readings in the database, so there is nothing to learn from.")
        print("Run this first:  python data/generate_dataset.py")
        print("             and:  python scripts/seed_db.py")
        return 1

    if len(frame) < MINIMUM_READINGS:
        print(f"Only {len(frame)} usable reading(s); at least {MINIMUM_READINGS} "
              f"are needed to split the data and cross-validate.")
        return 1

    print(f"Read {stored} reading(s) from the database, {len(frame)} usable.")
    if len(frame) != stored:
        print(f"  {stored - len(frame)} were dropped as missing or out of range.")

    X = frame[FEATURE_COLUMNS]
    y = frame[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    print(f"  {len(X_train)} for training, {len(X_test)} held back for testing.")
    print(f"  Comparing 4 models by {config.CV_FOLDS}-fold cross-validation "
          f"on the training rows.\n")

    pipelines = {}
    results = []

    for name, estimator in candidate_models():
        pipeline, result = evaluate(name, estimator, X_train, X_test, y_train, y_test)
        pipelines[name] = pipeline
        results.append(result)
        print(f"  ... {name} done")

    print()

    best = min(results, key=lambda result: result["cv"]["rmse"])
    best_pipeline = pipelines[best["name"]]

    print_comparison(results, best["name"])
    print()

    chart = draw_actual_vs_predicted(
        y_test, best_pipeline.predict(X_test), best["name"], best["test"]
    )

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, config.MODEL_PATH)

    encoded = encoded_column_names(best_pipeline)
    report = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {
            "readings_in_database": stored,
            "readings_used": len(frame),
            "locations": sorted(frame["location"].unique()),
            "hours": sorted(int(hour) for hour in frame["hour"].unique()),
            "days_of_week": [day for day in DAY_NAMES
                             if day in set(frame["day_of_week"])],
        },
        "features": {
            "target": TARGET_COLUMN,
            "inputs": FEATURE_COLUMNS,
            "encoding": "one-hot, all three features",
            "encoded_column_count": len(encoded),
            "encoded_columns": encoded,
        },
        "split": {
            "test_size": config.TEST_SIZE,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "cv_folds": config.CV_FOLDS,
            "random_state": config.RANDOM_STATE,
        },
        "selection": {
            "best_model": best["name"],
            "rule": (f"lowest mean RMSE across {config.CV_FOLDS} cross-validation "
                     f"folds of the training rows; the held-back test rows played "
                     f"no part in choosing"),
            "saved_model_fitted_on": "the training rows only, not refitted on all data",
            "tuning": "none; scikit-learn defaults with random_state fixed",
        },
        "models": results,
        "artifacts": {
            "model": str(config.MODEL_PATH.relative_to(config.BASE_DIR)),
            "metrics": str(config.METRICS_PATH.relative_to(config.BASE_DIR)),
            "chart": str(chart.relative_to(config.BASE_DIR)),
        },
    }
    config.METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n")

    print(f"Best model: {best['name']}")
    print(f"  chosen on cross-validated RMSE {best['cv']['rmse']:.3f} dB "
          f"(spread across folds {best['cv']['rmse_spread']:.3f})")
    print(f"  on the held-back readings: MAE {best['test']['mae']:.3f} dB, "
          f"RMSE {best['test']['rmse']:.3f} dB, R2 {best['test']['r2']:.3f}")
    print()
    print(f"  saved  {config.MODEL_PATH.relative_to(config.BASE_DIR)}")
    print(f"  saved  {config.METRICS_PATH.relative_to(config.BASE_DIR)}")
    print(f"  saved  {chart.relative_to(config.BASE_DIR)}")
    print()
    print("The web application loads that .joblib file; it does not train.")
    print("Run this script again after adding readings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())