
"""Tests for NumPy attendance calculations."""

import numpy as np
import pandas as pd
import pytest

from src.attendance.numpy_engine import calculate_attendance


@pytest.fixture
def settings():
    return {
        "project": "Student Attendance Portal",
        "task": "Day 21 NumPy Vector Calculations",
        "expected_records": 4,
        "subjects": [
            "Mathematics",
            "Science",
            "English",
            "Computer Science"
        ],
        "status_encoding": {
            "Present": 1.0,
            "Late": 0.5,
            "Absent": 0.0
        },
        "attendance_weights": [0.30, 0.25, 0.20, 0.25],
        "attendance_threshold": 75.0,
        "transformation_matrix": [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.25, 0.25, 0.50]
        ]
    }


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "record_id": [1, 2, 3, 4],
        "student_id": [101, 101, 102, 102],
        "attendance_date": [
            "2026-01-01",
            "2026-01-02",
            "2026-01-01",
            "2026-01-02"
        ],
        "subject": [
            "Mathematics",
            "Science",
            "English",
            "Computer Science"
        ],
        "status": [
            "Present",
            "Late",
            "Absent",
            "Present"
        ]
    })


def test_calculate_attendance_returns_dataframe(
    sample_data, settings
):
    results, tensor = calculate_attendance(
        sample_data, settings
    )

    assert isinstance(results, pd.DataFrame)
    assert isinstance(tensor, np.ndarray)


def test_correct_student_count(sample_data, settings):
    results, _ = calculate_attendance(
        sample_data, settings
    )

    assert len(results) == 2


def test_tensor_shape(sample_data, settings):
    results, tensor = calculate_attendance(
        sample_data, settings
    )

    assert tensor.shape == (2, 4, 3)


def test_tensor_counts(sample_data, settings):
    results, tensor = calculate_attendance(
        sample_data, settings
    )

    assert tensor.sum() == 4
    assert tensor[0, 0, 0] == 1
    assert tensor[0, 1, 1] == 1


def test_overall_attendance_calculation(
    sample_data, settings
):
    results, _ = calculate_attendance(
        sample_data, settings
    )

    student_101 = results[
        results["student_id"] == 101
    ].iloc[0]

    # One Present and one Late: (1 + 0.5) / 2 * 100
    assert student_101["overall_attendance_percentage"] == 75.0


def test_unknown_subject_is_allowed(settings):
    data = pd.DataFrame({
        "record_id": [1, 2],
        "student_id": [101, 101],
        "attendance_date": ["2026-01-01", "2026-01-02"],
        "subject": ["Mathematics", "Unknown"],
        "status": ["Present", "Late"]
    })

    results, tensor = calculate_attendance(data, settings)

    assert len(results) == 1
    assert tensor.sum() == 1
    assert results.iloc[0]["total_classes"] == 2


def test_invalid_subject_is_rejected(
    sample_data, settings
):
    sample_data.loc[0, "subject"] = "History"

    with pytest.raises(ValueError, match="Unexpected subject"):
        calculate_attendance(sample_data, settings)


def test_invalid_status_is_rejected(
    sample_data, settings
):
    sample_data.loc[0, "status"] = "Holiday"

    with pytest.raises(ValueError, match="Invalid attendance status"):
        calculate_attendance(sample_data, settings)


def test_missing_required_value_is_rejected(
    sample_data, settings
):
    sample_data.loc[0, "student_id"] = np.nan

    with pytest.raises(ValueError, match="cannot be missing"):
        calculate_attendance(sample_data, settings)


def test_duplicate_record_id_is_rejected(
    sample_data, settings
):
    sample_data.loc[1, "record_id"] = 1

    with pytest.raises(ValueError, match="Duplicate record IDs"):
        calculate_attendance(sample_data, settings)


def test_empty_dataframe_is_rejected(settings):
    data = pd.DataFrame()

    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_attendance(data, settings)


def test_wrong_input_type_is_rejected(settings):
    with pytest.raises(TypeError, match="pandas DataFrame"):
        calculate_attendance([], settings)


def test_missing_column_is_rejected(
    sample_data, settings
):
    sample_data = sample_data.drop(columns=["status"])

    with pytest.raises(ValueError, match="Missing required columns"):
        calculate_attendance(sample_data, settings)


def test_attendance_eligibility(
    sample_data, settings
):
    results, _ = calculate_attendance(
        sample_data, settings
    )

    student_101 = results[
        results["student_id"] == 101
    ].iloc[0]

    student_102 = results[
        results["student_id"] == 102
    ].iloc[0]

    assert bool(student_101["eligible"]) is True
    assert bool(student_102["eligible"]) is False


def test_result_columns_exist(sample_data, settings):
    results, _ = calculate_attendance(
        sample_data, settings
    )

    expected_columns = [
        "student_id",
        "overall_attendance_percentage",
        "weighted_attendance_score",
        "eligible",
        "total_classes",
        "metric_1",
        "metric_2",
        "metric_3",
        "mathematics_attendance",
        "science_attendance",
        "english_attendance",
        "computer_science_attendance"
    ]

    assert list(results.columns) == expected_columns


def test_no_negative_attendance(sample_data, settings):
    results, _ = calculate_attendance(
        sample_data, settings
    )

    assert (
        results["overall_attendance_percentage"] >= 0
    ).all()

    assert (
        results["overall_attendance_percentage"] <= 100
    ).all()
