
"""Generate reproducible synthetic student attendance records."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "attendance_settings.json"


def load_settings():
    """Load project settings from JSON."""
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def generate_attendance():
    """Generate the configured number of synthetic attendance records."""
    settings = load_settings()
    count = settings["target_records"]
    seed = settings["random_seed"]
    rng = np.random.default_rng(seed)

    start = pd.Timestamp(settings["date_range"]["start"])
    end = pd.Timestamp(settings["date_range"]["end"])
    days = (end - start).days + 1

    records = pd.DataFrame({
        "record_id": np.arange(1, count + 1),
        "student_id": [
            f"STU{number:05d}"
            for number in rng.integers(1, 5001, count)
        ],
        "attendance_date": (
            start + pd.to_timedelta(
                rng.integers(0, days, count), unit="D"
            )
        ),
        "subject": rng.choice(
            ["Mathematics", "Science", "English", "Computer Science"],
            count
        ),
        "status": rng.choice(
            ["Present", "Absent", "Late"],
            count,
            p=[0.75, 0.15, 0.10]
        ),
        "check_in_time": rng.choice(
            ["08:30", "08:45", "09:00", "09:15"],
            count
        )
    })

    generation = settings["generation"]

    missing_subject = rng.random(count) < generation[
        "missing_subject_rate"
    ]
    records.loc[missing_subject, "subject"] = None

    missing_checkin = rng.random(count) < generation[
        "missing_check_in_rate"
    ]
    records.loc[missing_checkin, "check_in_time"] = None

    duplicate_count = int(count * generation["duplicate_rate"])
    if duplicate_count:
        duplicates = records.iloc[:duplicate_count].copy()
        records = pd.concat(
            [records, duplicates], ignore_index=True
        )

    output_path = ROOT / settings["output_file"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(output_path, index=False)

    print(f"Generated records: {len(records)}")
    print(f"Unique original records: {count}")
    print(f"Output: {output_path}")

    return records


if __name__ == "__main__":
    generate_attendance()
