
"""NumPy vector calculations for the Student Attendance Portal."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
SETTINGS_FILE = ROOT_DIR / "config" / "numpy_settings.json"


def load_numpy_settings():
    """Load and validate NumPy configuration."""

    if not SETTINGS_FILE.exists():
        raise FileNotFoundError(f"Settings file not found: {SETTINGS_FILE}")

    with open(SETTINGS_FILE, "r", encoding="utf-8") as file:
        settings = json.load(file)

    subjects = settings["subjects"]
    weights = np.asarray(
        settings["attendance_weights"], dtype=float
    )
    matrix = np.asarray(
        settings["transformation_matrix"], dtype=float
    )
    encoding = settings["status_encoding"]

    if len(subjects) != 4 or len(set(subjects)) != 4:
        raise ValueError("Exactly four unique subjects are required.")

    if weights.shape != (4,):
        raise ValueError("Attendance weights must contain four values.")

    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Weights must be finite and non-negative.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Attendance weights must sum to 1.")

    if matrix.shape != (4, 3):
        raise ValueError("Transformation matrix must have shape (4, 3).")

    if not np.isfinite(matrix).all():
        raise ValueError("Transformation matrix must contain finite values.")

    if not 0 <= float(settings["attendance_threshold"]) <= 100:
        raise ValueError("Attendance threshold must be between 0 and 100.")

    if int(settings["expected_records"]) <= 0:
        raise ValueError("Expected records must be greater than zero.")

    if not encoding or not all(
        isinstance(value, (int, float))
        and np.isfinite(value)
        and 0 <= value <= 1
        for value in encoding.values()
    ):
        raise ValueError("Status encoding values must be between 0 and 1.")

    if not {"Present", "Late", "Absent"}.issubset(encoding):
        raise ValueError("Present, Late and Absent encodings are required.")

    return settings


def calculate_attendance(data, settings):
    """Calculate attendance using NumPy arrays and vector operations."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Attendance dataset cannot be empty.")

    required_columns = {
        "record_id",
        "student_id",
        "attendance_date",
        "subject",
        "status",
    }

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if data[list(required_columns)].isna().any().any():
        raise ValueError("Required attendance fields cannot be missing.")

    if data["record_id"].duplicated().any():
        raise ValueError("Duplicate record IDs detected.")

    subjects = settings["subjects"]
    encoding = settings["status_encoding"]
    weights = np.asarray(settings["attendance_weights"], dtype=float)
    transformation = np.asarray(
        settings["transformation_matrix"], dtype=float
    )

    # Allow Unknown subjects created by the preprocessing pipeline.
    allowed_subjects = set(subjects) | {"Unknown"}

    if not data["subject"].isin(allowed_subjects).all():
        raise ValueError("Unexpected subject detected.")

    if not data["status"].isin(encoding).all():
        raise ValueError("Invalid attendance status detected.")

    # Convert columns into NumPy arrays.
    student_ids = data["student_id"].to_numpy()
    subject_values = data["subject"].to_numpy()
    status_values = data["status"].map(encoding).to_numpy(dtype=float)

    # Assign a numeric index to every student.
    unique_students, student_codes = np.unique(
        student_ids, return_inverse=True
    )

    student_count = len(unique_students)
    subject_count = len(subjects)

    # Create a three-dimensional attendance tensor:
    # students x subjects x attendance status categories.
    attendance_tensor = np.zeros(
        (student_count, subject_count, 3),
        dtype=np.int64
    )

    subject_lookup = {
        subject: index
        for index, subject in enumerate(subjects)
    }

    status_lookup = {
        "Present": 0,
        "Late": 1,
        "Absent": 2
    }

    known_subject_mask = np.isin(subject_values, subjects)

    known_student_codes = student_codes[known_subject_mask]
    known_subject_codes = np.array(
        [subject_lookup[value] for value in subject_values[known_subject_mask]],
        dtype=int
    )

    known_status_codes = np.array(
        [status_lookup[value] for value in data["status"].to_numpy()[known_subject_mask]],
        dtype=int
    )

    # Vectorized aggregation using NumPy.
    np.add.at(
        attendance_tensor,
        (known_student_codes, known_subject_codes, known_status_codes),
        1
    )

    # Calculate total, present and late counts.
    total_matrix = attendance_tensor.sum(axis=2)
    present_matrix = attendance_tensor[:, :, 0]
    late_matrix = attendance_tensor[:, :, 1]

    # Present = 100%, Late = 50%, Absent = 0%.
    attendance_matrix = np.divide(
        (present_matrix + 0.5 * late_matrix) * 100,
        total_matrix,
        out=np.zeros((student_count, subject_count), dtype=float),
        where=total_matrix > 0
    )

    # Weighted attendance calculation using matrix multiplication.
    weighted_scores = attendance_matrix @ weights

    # Transform four subject attendance values into three metrics.
    transformed_scores = attendance_matrix @ transformation

    # Overall attendance includes Unknown-subject records too.
    # Late attendance receives half credit.
    total_classes = np.bincount(
        student_codes,
        minlength=student_count
    )

    score_totals = np.bincount(
        student_codes,
        weights=status_values,
        minlength=student_count
    )

    overall_percentage = np.divide(
        score_totals * 100,
        total_classes,
        out=np.zeros(student_count, dtype=float),
        where=total_classes > 0
    )

    threshold = float(settings["attendance_threshold"])

    results = pd.DataFrame({
        "student_id": unique_students,
        "overall_attendance_percentage": np.round(
            overall_percentage, 2
        ),
        "weighted_attendance_score": np.round(
            weighted_scores, 2
        ),
        "eligible": overall_percentage >= threshold,
        "total_classes": total_classes,
        "metric_1": np.round(transformed_scores[:, 0], 2),
        "metric_2": np.round(transformed_scores[:, 1], 2),
        "metric_3": np.round(transformed_scores[:, 2], 2)
    })

    # Add subject-wise attendance columns.
    for index, subject in enumerate(subjects):
        safe_name = subject.lower().replace(" ", "_")

        results[f"{safe_name}_attendance"] = np.round(
            attendance_matrix[:, index], 2
        )

    results = results.sort_values(
        "student_id"
    ).reset_index(drop=True)

    return results, attendance_tensor


def run_numpy_engine():
    """Execute NumPy calculations and generate a benchmark report."""

    settings = load_numpy_settings()

    input_file = ROOT_DIR / settings["input_file"]
    output_file = ROOT_DIR / settings["output_file"]
    report_file = ROOT_DIR / settings["report_file"]

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input attendance file not found: {input_file}"
        )

    data = pd.read_csv(input_file)

    expected_records = int(settings["expected_records"])

    if len(data) != expected_records:
        raise ValueError(
            f"Expected {expected_records} records, found {len(data)}."
        )

    memory_before = data.memory_usage(deep=True).sum() / (1024 ** 2)

    start_time = time.perf_counter()

    results, attendance_tensor = calculate_attendance(
        data, settings
    )

    execution_time = time.perf_counter() - start_time

    memory_after = results.memory_usage(deep=True).sum() / (1024 ** 2)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_file, index=False)

    report = {
        "project": settings["project"],
        "task": settings["task"],
        "input_records": int(len(data)),
        "unique_students": int(len(results)),
        "configured_subjects": int(len(settings["subjects"])),
        "unknown_subject_records": int(
            (~data["subject"].isin(settings["subjects"])).sum()
        ),
        "tensor_shape": list(attendance_tensor.shape),
        "output_records": int(len(results)),
        "average_attendance": round(
            float(results["overall_attendance_percentage"].mean()), 2
        ),
        "eligible_students": int(results["eligible"].sum()),
        "ineligible_students": int((~results["eligible"]).sum()),
        "execution_time_seconds": round(execution_time, 6),
        "records_per_second": round(
            len(data) / execution_time, 2
        ) if execution_time > 0 else 0,
        "input_memory_mb": round(float(memory_before), 3),
        "output_memory_mb": round(float(memory_after), 3),
        "numpy_version": np.__version__,
        "output_file": str(output_file.relative_to(ROOT_DIR))
    }

    with open(report_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== NUMPY ATTENDANCE REPORT ==========")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nNumPy attendance calculations completed successfully.")
    print(f"Output: {output_file}")
    print(f"Report: {report_file}")


if __name__ == "__main__":
    run_numpy_engine()
