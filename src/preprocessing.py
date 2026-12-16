
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_config(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_data(df, config):
    required = (
        ["student_id", config["target_column"]]
        + config["numeric_columns"]
        + config["categorical_columns"]
    )

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df["student_id"].isna().any():
        raise ValueError("Student IDs cannot be missing.")

    if df["student_id"].duplicated().any():
        raise ValueError("Duplicate student IDs found.")

    if df[config["target_column"]].isna().any():
        raise ValueError("Target column cannot contain missing values.")


def run_pipeline(config_path="config/settings.json"):
    start = time.perf_counter()
    config = load_config(config_path)

    input_path = Path(config["input_path"])

    if not input_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    raw = pd.read_csv(input_path)
    original_rows = len(raw)

    # Remove exact duplicate records.
    df = raw.drop_duplicates().copy()
    duplicates_removed = original_rows - len(df)

    validate_data(df, config)

    missing_before = int(df.isna().sum().sum())

    numeric = config["numeric_columns"]
    categorical = config["categorical_columns"]
    target = config["target_column"]

    for column in numeric:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # Split BEFORE learning preprocessing statistics.
    X = df.drop(columns=[target, "student_id"])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["test_size"],
        random_state=config["random_state"],
        stratify=y
    )

    X_train = X_train.copy()
    X_test = X_test.copy()

    # Learn numerical medians from training data only.
    for column in numeric:
        median = X_train[column].median()

        if pd.isna(median):
            raise ValueError(f"No valid numeric values: {column}")

        X_train[column] = X_train[column].fillna(median)
        X_test[column] = X_test[column].fillna(median)

    # Learn categorical modes from training data only.
    for column in categorical:
        mode = X_train[column].mode(dropna=True)

        if mode.empty:
            raise ValueError(f"No valid categories: {column}")

        fill_value = mode.iloc[0]

        X_train[column] = X_train[column].fillna(fill_value)
        X_test[column] = X_test[column].fillna(fill_value)

    # Learn IQR boundaries from training data only.
    outlier_counts = {}

    for column in numeric:
        q1 = X_train[column].quantile(0.25)
        q3 = X_train[column].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = int(
            ((X_train[column] < lower) |
             (X_train[column] > upper)).sum()
        )

        X_train[column] = X_train[column].clip(lower, upper)
        X_test[column] = X_test[column].clip(lower, upper)

        outlier_counts[column] = count

    # One-hot encoding: align test columns with training columns.
    X_train = pd.get_dummies(
        X_train, columns=categorical, dtype=int
    )

    X_test = pd.get_dummies(
        X_test, columns=categorical, dtype=int
    )

    X_test = X_test.reindex(
        columns=X_train.columns, fill_value=0
    )

    if X_train.isna().any().any() or X_test.isna().any().any():
        raise ValueError("Missing values remain after preprocessing.")

    # Save processed datasets.
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_output = X_train.copy()
    train_output[target] = y_train.to_numpy()

    test_output = X_test.copy()
    test_output[target] = y_test.to_numpy()

    train_output.to_csv(output_dir / "train.csv", index=False)
    test_output.to_csv(output_dir / "test.csv", index=False)

    elapsed = time.perf_counter() - start

    report = {
        "original_rows": original_rows,
        "cleaned_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "missing_before": missing_before,
        "missing_after": 0,
        "outliers_clipped_in_training": outlier_counts,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "training_percentage": 80,
        "testing_percentage": 20,
        "encoded_features": len(X_train.columns),
        "data_leakage_prevention": True,
        "execution_time_seconds": round(elapsed, 6),
        "records_per_second": round(len(raw) / elapsed, 2)
    }

    report_path = Path(config["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nDAY 22 PREPROCESSING SUCCESSFUL")
    print("=" * 45)

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nTraining file:", output_dir / "train.csv")
    print("Testing file:", output_dir / "test.csv")
    print("Report file:", report_path)


if __name__ == "__main__":
    run_pipeline()
