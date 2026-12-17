
"""Generate reproducible synthetic attendance records."""

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "regression_config.json"


def generate_dataset(config_path=CONFIG_PATH):
    """Generate and save synthetic student attendance data."""
    start_time = time.perf_counter()

    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    count = config["dataset"]["total_records"]
    seed = config["dataset"]["random_seed"]

    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("total_records must be a positive integer.")

    rng = np.random.default_rng(seed)

    total_classes = rng.integers(60, 201, count)
    classes_attended = np.array([
        rng.integers(0, total + 1) for total in total_classes
    ])

    assignment_score = rng.uniform(35, 100, count)
    previous_attendance = rng.uniform(40, 100, count)

    attendance_percentage = (
        (classes_attended / total_classes) * 100 * 0.60
        + previous_attendance * 0.25
        + assignment_score * 0.15
        + rng.normal(0, 2, count)
    )

    attendance_percentage = np.clip(
        attendance_percentage, 0, 100
    )

    dataframe = pd.DataFrame({
        "classes_attended": classes_attended,
        "total_classes": total_classes,
        "assignment_score": assignment_score.round(2),
        "previous_attendance": previous_attendance.round(2),
        "attendance_percentage": attendance_percentage.round(2)
    })

    output_path = ROOT / config["dataset"]["output_file"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False)

    elapsed = time.perf_counter() - start_time

    return {
        "records": len(dataframe),
        "output_file": str(output_path.relative_to(ROOT)),
        "generation_time_seconds": round(elapsed, 6),
        "records_per_second": round(len(dataframe) / elapsed, 2)
    }


if __name__ == "__main__":
    result = generate_dataset()
    print(json.dumps(result, indent=4))
