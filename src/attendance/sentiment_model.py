
"""Production-style SVM sentiment classification pipeline."""

import json
import logging
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "sentiment_config.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "feedback_id",
    "feedback_text",
    "sentiment",
}


def load_config():
    """Load configuration and validate required settings."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH}"
        )

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    required = [
        "input_file",
        "model_file",
        "report_file",
        "output_file",
        "dataset_size",
        "random_state",
        "test_size",
        "max_features",
        "ngram_range",
        "min_df",
        "max_iter",
    ]

    missing = [key for key in required if key not in config]

    if missing:
        raise ValueError(f"Missing configuration keys: {missing}")

    if not 0 < config["test_size"] < 1:
        raise ValueError("test_size must be between 0 and 1")

    for key in ("max_features", "min_df", "max_iter"):
        if (
            not isinstance(config[key], int)
            or isinstance(config[key], bool)
            or config[key] <= 0
        ):
            raise ValueError(f"{key} must be a positive integer")

    if (
        not isinstance(config["random_state"], int)
        or isinstance(config["random_state"], bool)
    ):
        raise ValueError("random_state must be an integer")

    ngram_range = config["ngram_range"]

    if (
        not isinstance(ngram_range, list)
        or len(ngram_range) != 2
        or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            for value in ngram_range
        )
        or ngram_range[0] < 1
        or ngram_range[0] > ngram_range[1]
    ):
        raise ValueError("Invalid ngram_range")

    return config


def load_dataset(path):
    """Load and validate student feedback dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError("Dataset cannot be empty")

    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if dataframe[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Dataset contains missing required values")

    if dataframe["feedback_id"].duplicated().any():
        raise ValueError("Duplicate feedback IDs found")

    if not dataframe["feedback_id"].map(
        lambda value: isinstance(value, (int, float))
        and not isinstance(value, bool)
        and pd.notna(value)
        and float(value).is_integer()
        and value > 0
    ).all():
        raise ValueError("Feedback IDs must be positive integers")

    dataframe["feedback_text"] = (
        dataframe["feedback_text"].astype(str).str.strip()
    )

    if dataframe["feedback_text"].eq("").any():
        raise ValueError("Feedback text cannot be empty")

    dataframe["sentiment"] = (
        dataframe["sentiment"].astype(str).str.strip()
    )

    if dataframe["sentiment"].nunique() < 2:
        raise ValueError("At least two sentiment classes are required")

    return dataframe


def build_pipeline(config):
    """Build TF-IDF and Linear SVM classification pipeline."""
    vectorizer = TfidfVectorizer(
        max_features=config["max_features"],
        ngram_range=tuple(config["ngram_range"]),
        min_df=config["min_df"],
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=True,
    )

    classifier = LinearSVC(
        C=1.0,
        max_iter=config["max_iter"],
        random_state=config["random_state"],
    )

    return Pipeline([
        ("tfidf", vectorizer),
        ("classifier", classifier),
    ])


def main():
    """Train, evaluate, benchmark and save sentiment model."""
    total_start = time.perf_counter()

    config = load_config()

    input_path = ROOT / config["input_file"]
    model_path = ROOT / config["model_file"]
    report_path = ROOT / config["report_file"]
    output_path = ROOT / config["output_file"]

    for path in (model_path, report_path, output_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Loading student feedback dataset")

    dataframe = load_dataset(input_path)

    if len(dataframe) != config["dataset_size"]:
        raise ValueError(
            f"Expected {config['dataset_size']} records, "
            f"found {len(dataframe)}"
        )

    X = dataframe["feedback_text"]
    y = dataframe["sentiment"]

    LOGGER.info("Total records: %s", len(dataframe))
    LOGGER.info("Class distribution:\n%s", y.value_counts().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["test_size"],
        random_state=config["random_state"],
        stratify=y,
    )

    model = build_pipeline(config)

    LOGGER.info("Starting SVM training")

    training_start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - training_start

    LOGGER.info("SVM training completed")

    prediction_start = time.perf_counter()
    predictions = model.predict(X_test)
    prediction_time = time.perf_counter() - prediction_start

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    labels = sorted(y.unique())

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    joblib.dump(model, model_path)

    prediction_dataframe = pd.DataFrame({
        "feedback_id": dataframe.loc[
            y_test.index, "feedback_id"
        ].values,
        "feedback_text": X_test.values,
        "actual_sentiment": y_test.values,
        "predicted_sentiment": predictions,
    })

    prediction_dataframe.to_csv(output_path, index=False)

    total_time = time.perf_counter() - total_start

    benchmark = {
        "project": "Student Attendance Portal",
        "task": "Day 23 - Sentiment Classification",
        "model": "TF-IDF + LinearSVC",
        "dataset_records": int(len(dataframe)),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "class_distribution": {
            str(key): int(value)
            for key, value in y.value_counts().items()
        },
        "accuracy": float(accuracy),
        "accuracy_percentage": round(float(accuracy) * 100, 2),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": labels,
        "training_time_seconds": round(training_time, 6),
        "prediction_time_seconds": round(prediction_time, 6),
        "total_execution_time_seconds": round(total_time, 6),
        "training_records_per_second": round(
            len(X_train) / training_time, 2
        ) if training_time > 0 else None,
        "prediction_records_per_second": round(
            len(X_test) / prediction_time, 2
        ) if prediction_time > 0 else None,
        "sklearn_version": sklearn.__version__,
        "model_path": str(model_path.relative_to(ROOT)),
        "predictions_path": str(output_path.relative_to(ROOT)),
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(benchmark, file, indent=4)

    print("\n" + "=" * 55)
    print("STUDENT SENTIMENT CLASSIFICATION RESULTS")
    print("=" * 55)
    print(f"Model                 : TF-IDF + LinearSVC")
    print(f"Dataset records      : {len(dataframe):,}")
    print(f"Training records     : {len(X_train):,}")
    print(f"Testing records      : {len(X_test):,}")
    print(f"Accuracy             : {accuracy * 100:.2f}%")
    print(f"Training time        : {training_time:.6f} seconds")
    print(f"Prediction time      : {prediction_time:.6f} seconds")
    print(f"Total execution time : {total_time:.6f} seconds")

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0,
    ))

    print("CONFUSION MATRIX")
    print(matrix)

    print(f"\nSaved model: {model_path}")
    print(f"Saved predictions: {output_path}")
    print(f"Saved benchmark: {report_path}")

    LOGGER.info("Sentiment classification completed successfully")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as error:
        LOGGER.error("Pipeline validation failed: %s", error)
        raise SystemExit(1)
    except Exception:
        LOGGER.exception("Unexpected sentiment pipeline failure")
        raise SystemExit(1)
