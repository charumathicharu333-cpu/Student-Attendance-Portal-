
import json

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import validate_data, run_pipeline


@pytest.fixture
def sample_config(tmp_path):
    return {
        "input_path": str(tmp_path / "input.csv"),
        "output_dir": str(tmp_path / "processed"),
        "report_path": str(tmp_path / "report.json"),
        "target_column": "attendance_status",
        "test_size": 0.2,
        "random_state": 42,
        "expected_records": 100,
        "numeric_columns": [
            "attendance_percentage",
            "study_hours",
            "internal_marks"
        ],
        "categorical_columns": ["department", "subject"],
        "outlier_method": "iqr",
        "missing_value_strategy": "median",
        "categorical_missing_strategy": "most_frequent"
    }


@pytest.fixture
def sample_data():
    records = 100

    df = pd.DataFrame({
        "student_id": range(1001, 1001 + records),
        "attendance_percentage": np.linspace(50, 100, records),
        "study_hours": np.linspace(1, 8, records),
        "internal_marks": np.linspace(40, 95, records),
        "department": ["CSE", "ECE"] * 50,
        "subject": ["Java", "Python"] * 50,
        "attendance_status": ["Present", "Absent"] * 50
    })

    df.loc[0, "attendance_percentage"] = np.nan
    df.loc[1, "department"] = None
    df.loc[2, "study_hours"] = 100

    return df


def test_valid_dataset(sample_data, sample_config):
    validate_data(sample_data, sample_config)


def test_empty_dataset(sample_config):
    df = pd.DataFrame(columns=[
        "student_id",
        "attendance_percentage",
        "study_hours",
        "internal_marks",
        "department",
        "subject",
        "attendance_status"
    ])

    with pytest.raises(ValueError, match="empty"):
        validate_data(df, sample_config)


def test_missing_required_column(sample_data, sample_config):
    df = sample_data.drop(columns=["department"])

    with pytest.raises(ValueError, match="Missing columns"):
        validate_data(df, sample_config)


def test_missing_student_id(sample_data, sample_config):
    df = sample_data.copy()
    df.loc[0, "student_id"] = np.nan

    with pytest.raises(ValueError, match="Student IDs"):
        validate_data(df, sample_config)


def test_duplicate_student_ids(sample_data, sample_config):
    df = sample_data.copy()
    df.loc[1, "student_id"] = df.loc[0, "student_id"]

    with pytest.raises(ValueError, match="Duplicate student IDs"):
        validate_data(df, sample_config)


def test_missing_target(sample_data, sample_config):
    df = sample_data.copy()
    df.loc[0, "attendance_status"] = np.nan

    with pytest.raises(ValueError, match="Target column"):
        validate_data(df, sample_config)


def test_all_numeric_values_missing(
    sample_data, sample_config, tmp_path
):
    df = sample_data.copy()
    df["study_hours"] = np.nan
    input_path = tmp_path / "input.csv"
    df.to_csv(input_path, index=False)

    config_path = tmp_path / "settings.json"
    config_path.write_text(json.dumps(sample_config))

    with pytest.raises(ValueError, match="No valid numeric values"):
        run_pipeline(str(config_path))


def test_complete_preprocessing_pipeline(
    sample_data, sample_config, tmp_path
):
    df = sample_data.copy()

    # Add one exact duplicate record.
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    input_path = tmp_path / "input.csv"
    df.to_csv(input_path, index=False)

    config_path = tmp_path / "settings.json"
    config_path.write_text(json.dumps(sample_config))

    run_pipeline(str(config_path))

    train = pd.read_csv(
        tmp_path / "processed" / "train.csv"
    )
    test = pd.read_csv(
        tmp_path / "processed" / "test.csv"
    )

    report = json.loads(
        (tmp_path / "report.json").read_text()
    )

    assert len(train) == 80
    assert len(test) == 20
    assert report["duplicates_removed"] == 1
    assert report["cleaned_rows"] == 100
    assert report["data_leakage_prevention"] is True
    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0
    assert list(train.columns) == list(test.columns)
