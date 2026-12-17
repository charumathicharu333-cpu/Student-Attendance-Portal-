
"""Train and evaluate a student attendance regression model."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "regression_config.json"

REQUIRED_COLUMNS = {
    "classes_attended",
    "total_classes",
    "assignment_score",
    "previous_attendance",
    "attendance_percentage"
}


def train_model(config_path=CONFIG_PATH):
    """Validate data, train model and measure performance."""
    start = time.perf_counter()

    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError("Regression configuration not found.")

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    dataset_path = ROOT / config["dataset"]["output_file"]

    if not dataset_path.is_file():
        raise FileNotFoundError("Regression dataset not found.")

    df = pd.read_csv(dataset_path)

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if not REQUIRED_COLUMNS.issubset(df.columns):
        raise ValueError("Dataset is missing required columns.")

    features = config["model"]["features"]
    target = config["model"]["target"]

    if not features or target in features:
        raise ValueError("Invalid feature or target configuration.")

    if not set(features + [target]).issubset(df.columns):
        raise ValueError("Configured columns are missing.")

    numeric = df[features + [target]].apply(
        pd.to_numeric, errors="coerce"
    )

    if numeric.isna().any().any():
        raise ValueError("Dataset contains missing or non-numeric values.")

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Dataset contains infinite values.")

    if ((numeric["classes_attended"] < 0) |
        (numeric["total_classes"] <= 0) |
        (numeric["classes_attended"] > numeric["total_classes"])).any():
        raise ValueError("Invalid class attendance values.")

    for column in ["assignment_score", "previous_attendance",
                   "attendance_percentage"]:
        if not numeric[column].between(0, 100).all():
            raise ValueError(f"{column} must be between 0 and 100.")

    X = numeric[features]
    y = numeric[target]

    test_size = config["model"]["test_size"]

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=config["model"]["random_state"]
    )

    model = LinearRegression()

    training_start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - training_start

    prediction_start = time.perf_counter()
    predictions = model.predict(X_test)
    prediction_time = time.perf_counter() - prediction_start

    mse = mean_squared_error(y_test, predictions)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    elapsed = time.perf_counter() - start

    report = {
        "records": len(df),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "features": features,
        "target": target,
        "metrics": {
            "mse": round(float(mse), 6),
            "rmse": round(rmse, 6),
            "mae": round(float(mae), 6),
            "r2_score": round(float(r2), 6)
        },
        "timings": {
            "training_seconds": round(training_time, 6),
            "prediction_seconds": round(prediction_time, 6),
            "total_seconds": round(elapsed, 6),
            "records_per_second": round(len(df) / elapsed, 2)
        },
        "model": "Scikit-Learn LinearRegression"
    }

    report_path = ROOT / config["benchmark"]["report_file"]
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report


if __name__ == "__main__":
    print(json.dumps(train_model(), indent=4))
