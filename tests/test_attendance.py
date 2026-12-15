
"""Automated tests for Student Attendance Portal."""

import pandas as pd
import pytest

from src.attendance.validation import validate_attendance


@pytest.fixture
def valid_data():
    return pd.DataFrame({
        "record_id": [1, 2, 3],
        "student_id": ["STU00001", "STU00002", "STU00003"],
        "attendance_date": [
            "2026-01-01", "2026-01-02", "2026-01-03"
        ],
        "subject": ["Math", "Science", "English"],
        "status": ["Present", "Absent", "Late"],
        "check_in_time": ["08:30", "Unknown", "09:00"]
    })


def test_valid_attendance(valid_data):
    assert validate_attendance(valid_data) is True


def test_empty_dataset():
    with pytest.raises(ValueError):
        validate_attendance(pd.DataFrame())


def test_non_dataframe_input():
    with pytest.raises(TypeError):
        validate_attendance([1, 2, 3])


def test_missing_column(valid_data):
    data = valid_data.drop(columns=["subject"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_attendance(data)


def test_duplicate_record_ids(valid_data):
    valid_data.loc[1, "record_id"] = 1
    with pytest.raises(ValueError, match="Duplicate record IDs"):
        validate_attendance(valid_data)


def test_missing_record_id(valid_data):
    valid_data.loc[0, "record_id"] = None
    with pytest.raises(ValueError, match="Record IDs"):
        validate_attendance(valid_data)


def test_missing_student_id(valid_data):
    valid_data.loc[0, "student_id"] = None
    with pytest.raises(ValueError, match="Student IDs"):
        validate_attendance(valid_data)


def test_invalid_status(valid_data):
    valid_data.loc[0, "status"] = "Holiday"
    with pytest.raises(ValueError, match="Invalid attendance status"):
        validate_attendance(valid_data)


def test_invalid_date(valid_data):
    valid_data.loc[0, "attendance_date"] = "not-a-date"
    with pytest.raises(ValueError, match="Invalid attendance dates"):
        validate_attendance(valid_data)


def test_missing_subject_allowed(valid_data):
    valid_data.loc[0, "subject"] = None
    assert validate_attendance(valid_data) is True


def test_missing_checkin_allowed(valid_data):
    valid_data.loc[0, "check_in_time"] = None
    assert validate_attendance(valid_data) is True


def test_all_allowed_statuses(valid_data):
    valid_data["status"] = ["Present", "Absent", "Late"]
    assert validate_attendance(valid_data) is True


def test_invalid_column_types():
    with pytest.raises(TypeError):
        validate_attendance("invalid dataset")


def test_extra_columns_allowed(valid_data):
    valid_data["classroom"] = ["A", "B", "C"]
    assert validate_attendance(valid_data) is True
