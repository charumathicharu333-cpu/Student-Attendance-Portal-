
"""Prepare and validate 60,000 attendance records for Transformer generation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "transformer_config.json"

REQUIRED_COLUMNS = [
    "record_id",
    "student_id",
    "attendance_date",
    "subject",
    "status",
    "check_in_time",
]

VALID_STATUSES = {"Present", "Absent", "Late"}

VALID_SUBJECTS = {
    "Mathematics",
    "Science",
    "English",
    "Computer Science",
    "Unknown",
}


def load_config():
    """Load and validate Transformer configuration."""
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Missing configuration: {CONFIG_PATH}"
        )

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    required_settings = [
        "target_records",
        "synthetic_records",
        "random_seed",
        "batch_size",
        "input_file",
    ]

    for setting in required_settings:
        if setting not in config:
            raise ValueError(
                f"Missing configuration setting: {setting}"
            )

    if config["target_records"] <= 0:
        raise ValueError("target_records must be positive")

    if config["synthetic_records"] < 0:
        raise ValueError("synthetic_records cannot be negative")

    if config["batch_size"] <= 0:
        raise ValueError("batch_size must be positive")

    expected_original = (
        config["target_records"] - config["synthetic_records"]
    )

    if expected_original <= 0:
        raise ValueError("Invalid original record count")

    return config


def validate_records(data):
    """Validate attendance records before generation."""
    missing = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if data.empty:
        raise ValueError("Attendance dataset is empty")

    if data["record_id"].isna().any():
        raise ValueError("record_id cannot contain missing values")

    if data["record_id"].duplicated().any():
        raise ValueError("Duplicate record IDs found")

    if data["student_id"].isna().any():
        raise ValueError("student_id cannot contain missing values")

    if data["subject"].isna().any():
        raise ValueError("Subject cannot contain missing values")

    if not data["subject"].isin(VALID_SUBJECTS).all():
        invalid = sorted(
            set(data["subject"].dropna()) - VALID_SUBJECTS
        )
        raise ValueError(
            f"Invalid subjects found: {invalid}"
        )

    if not data["status"].isin(VALID_STATUSES).all():
        raise ValueError("Invalid attendance status found")

    dates = pd.to_datetime(
        data["attendance_date"],
        errors="coerce",
    )

    if dates.isna().any():
        raise ValueError("Invalid attendance dates found")

    return True


def create_synthetic_records(original, count, seed):
    """Create reproducible additional records with unique IDs."""
    if count == 0:
        return original.iloc[0:0].copy()

    if original.empty:
        raise ValueError(
            "Cannot generate records from an empty dataset"
        )

    rng = np.random.default_rng(seed)

    source = original.reset_index(drop=True)

    selected = source.iloc[
        rng.integers(0, len(source), size=count)
    ].copy()

    maximum_id = int(original["record_id"].max())

    selected["record_id"] = np.arange(
        maximum_id + 1,
        maximum_id + count + 1,
    )

    selected["student_id"] = [
        f"STU{number:05d}"
        for number in rng.integers(1, 5001, count)
    ]

    selected["attendance_date"] = pd.to_datetime(
        selected["attendance_date"]
    )

    selected["subject"] = rng.choice(
        [
            "Mathematics",
            "Science",
            "English",
            "Computer Science",
        ],
        size=count,
    )

    selected["status"] = rng.choice(
        ["Present", "Absent", "Late"],
        size=count,
        p=[0.75, 0.15, 0.10],
    )

    selected["check_in_time"] = rng.choice(
        ["08:30", "08:45", "09:00", "09:15"],
        size=count,
    )

    return selected[REQUIRED_COLUMNS]


def prepare_dataset():
    """Prepare the final validated 60,000-record dataset."""
    config = load_config()

    input_path = ROOT / config["input_file"]

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    original = pd.read_csv(input_path)

    validate_records(original)

    expected_original = (
        config["target_records"] - config["synthetic_records"]
    )

    if len(original) != expected_original:
        raise ValueError(
            f"Expected {expected_original} original records, "
            f"found {len(original)}"
        )

    synthetic = create_synthetic_records(
        original,
        config["synthetic_records"],
        config["random_seed"],
    )

    combined = pd.concat(
        [original, synthetic],
        ignore_index=True,
    )

    combined["attendance_date"] = pd.to_datetime(
        combined["attendance_date"]
    ).dt.strftime("%Y-%m-%d")

    combined = combined[REQUIRED_COLUMNS]

    validate_records(combined)

    if len(combined) != config["target_records"]:
        raise ValueError(
            "Final dataset record count mismatch"
        )

    if combined["record_id"].nunique() != len(combined):
        raise ValueError("Duplicate IDs in final dataset")

    return combined


if __name__ == "__main__":
    dataset = prepare_dataset()

    print("\nDAY 24 DATA PREPARATION SUCCESSFUL")
    print("----------------------------------")
    print("Total records:", len(dataset))
    print("Unique students:", dataset["student_id"].nunique())
    print(
        "Unique record IDs:",
        dataset["record_id"].nunique(),
    )
    print(
        "Missing values:",
        int(dataset.isna().sum().sum()),
    )

    print("\nSubject distribution:")
    print(dataset["subject"].value_counts().to_string())

    print("\nAttendance distribution:")
    print(dataset["status"].value_counts().to_string())
