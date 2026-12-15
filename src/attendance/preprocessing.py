
"""Clean and benchmark the student attendance dataset."""

import json
import time
from pathlib import Path

import pandas as pd

from src.attendance.validation import validate_attendance


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "attendance_settings.json"


def preprocess_attendance():
    """Clean attendance data and generate performance report."""

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    input_path = ROOT / settings["output_file"]
    report_path = ROOT / settings["report_file"]

    start_time = time.perf_counter()

    raw = pd.read_csv(input_path)
    original_rows = len(raw)
    memory_before = raw.memory_usage(deep=True).sum() / (1024 ** 2)

    # Remove exact duplicate rows first.
    cleaned = raw.drop_duplicates().copy()
    duplicates_removed = original_rows - len(cleaned)

    # Validate the remaining records.
    validate_attendance(cleaned)

    # Handle missing values.
    missing_before = int(cleaned.isna().sum().sum())

    cleaned["subject"] = cleaned["subject"].fillna(
        settings["preprocessing"]["missing_subject_value"]
    )
    cleaned["check_in_time"] = cleaned["check_in_time"].fillna(
        "Unknown"
    )

    cleaned["attendance_date"] = pd.to_datetime(
        cleaned["attendance_date"], errors="raise"
    )

    missing_after = int(cleaned.isna().sum().sum())

    if missing_after != 0:
        raise ValueError("Missing values remain after preprocessing.")

    output_path = ROOT / "data" / "attendance" / "cleaned_attendance.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)

    elapsed = time.perf_counter() - start_time
    memory_after = cleaned.memory_usage(deep=True).sum() / (1024 ** 2)

    report = {
        "project": settings["project"],
        "original_rows": original_rows,
        "cleaned_rows": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "memory_before_mb": round(memory_before, 3),
        "memory_after_mb": round(memory_after, 3),
        "execution_time_seconds": round(elapsed, 6),
        "records_per_second": round(len(cleaned) / elapsed, 2),
        "output_file": str(output_path.relative_to(ROOT))
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nSTUDENT ATTENDANCE PREPROCESSING REPORT")
    print("-" * 45)

    for key, value in report.items():
        print(f"{key}: {value}")

    return report


if __name__ == "__main__":
    preprocess_attendance()
