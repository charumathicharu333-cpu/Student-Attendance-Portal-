
"""Tests for the Day 22 exploratory visualization pipeline."""

import json

import numpy as np
import pandas as pd
import pytest

from src.attendance import visualization as viz


@pytest.fixture
def sample_data():
    """Create a small synthetic attendance dataset."""
    return pd.DataFrame({
        "student_id": [1001, 1002, 1003, 1004, 1005, 1006],
        "department": ["CSE", "IT", None, "CSE", "IT", "CSE"],
        "subject": ["Python", "DBMS", "Java", "Python", "DBMS", "Java"],
        "attendance_percentage": [80, 75, np.nan, 90, 65, 85],
        "study_hours": [2, 3, 1, 4, 2, 3],
        "internal_marks": [70, 65, 80, 90, 55, 85],
        "attendance_status": [
            "Present", "Present", "Late",
            "Present", "Absent", "Present"
        ],
    })


@pytest.fixture
def settings():
    """Return test visualization settings."""
    return {
        "project": "Student Attendance Portal",
        "task": "Visualization Tests",
        "input_file": "data/test_attendance.csv",
        "expected_records": 6,
        "allow_extra_input_records": False,
        "required_columns": [
            "student_id",
            "department",
            "subject",
            "attendance_percentage",
            "study_hours",
            "internal_marks",
            "attendance_status",
        ],
        "numerical_columns": [
            "attendance_percentage",
            "study_hours",
            "internal_marks",
        ],
        "output_directory": "outputs/test_charts",
        "report_file": "reports/test_visualization_report.json",
        "image_dpi": 80,
        "figure_width": 8,
        "figure_height": 5,
        "attendance_min": 0,
        "attendance_max": 100,
        "marks_min": 0,
        "marks_max": 150,
        "chart_names": [
            "correlation_heatmap.png",
            "feature_heatmap.png",
            "attendance_distribution.png",
            "attendance_marks_relationship.png",
        ],
    }


def prepare_dataset(tmp_path, monkeypatch, sample_data):
    """Write sample data and point the module to a temporary project."""
    monkeypatch.setattr(viz, "ROOT", tmp_path)

    input_path = tmp_path / "data" / "test_attendance.csv"
    input_path.parent.mkdir(parents=True, exist_ok=True)

    sample_data.to_csv(input_path, index=False)


def test_load_settings_success():
    """The project visualization configuration loads correctly."""
    config = viz.load_settings()

    assert config["expected_records"] == 50000
    assert len(config["chart_names"]) == 4


def test_load_dataset_preserves_records_and_imputes(
    tmp_path, monkeypatch, sample_data, settings
):
    """Missing values are handled without deleting records."""
    prepare_dataset(tmp_path, monkeypatch, sample_data)

    frame = viz.load_dataset(settings)

    assert len(frame) == 6
    assert frame["attendance_percentage"].isna().sum() == 0
    assert frame["department"].isna().sum() == 0

    assert frame.attrs["numerical_imputed"]["attendance_percentage"] == 1
    assert frame.attrs["categorical_imputed"]["department"] == 1

    assert "Unknown" in frame["department"].values


def test_missing_input_file_raises_error(
    tmp_path, monkeypatch, settings
):
    """A missing dataset produces a clear error."""
    monkeypatch.setattr(viz, "ROOT", tmp_path)

    with pytest.raises(FileNotFoundError):
        viz.load_dataset(settings)


def test_missing_required_column_raises_error(
    tmp_path, monkeypatch, sample_data, settings
):
    """Missing required columns are rejected."""
    sample_data = sample_data.drop(columns=["subject"])
    prepare_dataset(tmp_path, monkeypatch, sample_data)

    with pytest.raises(ValueError, match="Missing columns"):
        viz.load_dataset(settings)


def test_insufficient_records_raise_error(
    tmp_path, monkeypatch, sample_data, settings
):
    """Datasets smaller than the configured size are rejected."""
    settings["expected_records"] = 10
    prepare_dataset(tmp_path, monkeypatch, sample_data)

    with pytest.raises(ValueError, match="Expected at least"):
        viz.load_dataset(settings)


def test_invalid_numeric_value_raises_error(
    tmp_path, monkeypatch, sample_data, settings
):
    """Non-numeric values are rejected."""
    # Convert to object first to support pandas 3.x.
    sample_data["attendance_percentage"] = (
        sample_data["attendance_percentage"].astype(object)
    )
    sample_data.loc[0, "attendance_percentage"] = "invalid"

    prepare_dataset(tmp_path, monkeypatch, sample_data)

    with pytest.raises(ValueError, match="Invalid numerical"):
        viz.load_dataset(settings)


def test_out_of_range_attendance_raises_error(
    tmp_path, monkeypatch, sample_data, settings
):
    """Attendance percentages outside 0-100 are rejected."""
    sample_data.loc[0, "attendance_percentage"] = 120
    prepare_dataset(tmp_path, monkeypatch, sample_data)

    with pytest.raises(ValueError, match="Attendance percentage"):
        viz.load_dataset(settings)


def test_out_of_range_marks_raise_error(
    tmp_path, monkeypatch, sample_data, settings
):
    """Internal marks above the configured maximum are rejected."""
    sample_data.loc[0, "internal_marks"] = 200
    prepare_dataset(tmp_path, monkeypatch, sample_data)

    with pytest.raises(ValueError, match="Internal marks"):
        viz.load_dataset(settings)


def test_negative_study_hours_raise_error(
    tmp_path, monkeypatch, sample_data, settings
):
    """Negative study hours are rejected."""
    sample_data.loc[0, "study_hours"] = -2
    prepare_dataset(tmp_path, monkeypatch, sample_data)

    with pytest.raises(ValueError, match="Study hours"):
        viz.load_dataset(settings)


def test_visualizations_generate_four_files(
    tmp_path, monkeypatch, sample_data, settings
):
    """All four chart images are generated successfully."""
    monkeypatch.setattr(viz, "ROOT", tmp_path)

    paths = viz.create_visualizations(sample_data, settings)

    assert len(paths) == 4

    for relative_path in paths:
        chart = tmp_path / relative_path
        assert chart.is_file()
        assert chart.stat().st_size > 0


def test_visualization_report_is_created(
    tmp_path, monkeypatch, sample_data, settings
):
    """The complete pipeline writes a benchmark report."""
    prepare_dataset(tmp_path, monkeypatch, sample_data)

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(settings),
        encoding="utf-8"
    )

    report = viz.run_visualization(config_path)

    report_path = tmp_path / settings["report_file"]

    assert report_path.is_file()
    assert report["records_processed"] == 6
    assert report["charts_count"] == 4
    assert report["total_values_imputed"] == 2
    assert report["status"] == "success"
