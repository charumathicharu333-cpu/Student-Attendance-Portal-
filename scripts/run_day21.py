
"""Run the complete Day 21 Student Attendance Portal pipeline."""

import subprocess
import sys
import time
from pathlib import Path

# Add the project root to Python's import path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attendance.generator import generate_attendance
from src.attendance.preprocessing import preprocess_attendance
from src.attendance.numpy_engine import run_numpy_engine


def run_day21():
    """Execute generation, preprocessing, NumPy and tests."""

    start_time = time.perf_counter()

    print("\n" + "=" * 60)
    print("STUDENT ATTENDANCE PORTAL - DAY 21")
    print("=" * 60)

    print("\nSTEP 1: GENERATING ATTENDANCE DATA")
    print("-" * 60)

    generated_data = generate_attendance()

    if generated_data.empty:
        raise RuntimeError("Attendance generation produced no records.")

    print("\nSTEP 2: PREPROCESSING ATTENDANCE DATA")
    print("-" * 60)

    preprocessing_report = preprocess_attendance()

    if preprocessing_report["missing_values_after"] != 0:
        raise RuntimeError("Preprocessing left missing values.")

    print("\nSTEP 3: RUNNING NUMPY VECTOR CALCULATIONS")
    print("-" * 60)

    run_numpy_engine()

    print("\nSTEP 4: RUNNING AUTOMATED TESTS")
    print("-" * 60)

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-v"],
        cwd=ROOT,
        check=False
    )

    if result.returncode != 0:
        raise RuntimeError("Automated tests failed.")

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 60)
    print("DAY 21 PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Generated rows: {len(generated_data)}")
    print(f"Cleaned rows: {preprocessing_report['cleaned_rows']}")
    print(
        "Duplicate rows removed: "
        f"{preprocessing_report['duplicates_removed']}"
    )
    print(f"Total pipeline time: {elapsed:.4f} seconds")

    print("\nGENERATED OUTPUT FILES")
    print("-" * 60)
    print("data/attendance/attendance.csv")
    print("data/attendance/cleaned_attendance.csv")
    print("data/attendance/numpy_results.csv")
    print("reports/attendance_report.json")
    print("reports/numpy_benchmark.json")


if __name__ == "__main__":
    try:
        run_day21()
    except Exception as error:
        print(f"\nPIPELINE FAILED: {error}")
        sys.exit(1)
