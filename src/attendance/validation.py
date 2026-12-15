
"""Input validation for attendance datasets."""

import pandas as pd

REQUIRED_COLUMNS = [
    "record_id",
    "student_id",
    "attendance_date",
    "subject",
    "status",
    "check_in_time"
]

ALLOWED_STATUSES = {"Present", "Absent", "Late"}


def validate_attendance(data):
    """Validate attendance data and reject invalid records."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Attendance dataset cannot be empty.")

    missing_columns = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if data["record_id"].isna().any():
        raise ValueError("Record IDs cannot be missing.")

    if data["record_id"].duplicated().any():
        raise ValueError("Duplicate record IDs detected.")

    if data["student_id"].isna().any():
        raise ValueError("Student IDs cannot be missing.")

    if not data["status"].isin(ALLOWED_STATUSES).all():
        raise ValueError("Invalid attendance status detected.")

    dates = pd.to_datetime(
        data["attendance_date"],
        errors="coerce",
        format="mixed"
    )

    if dates.isna().any():
        raise ValueError("Invalid attendance dates detected.")

    return True
