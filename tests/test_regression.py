
import json

import numpy as np
import pandas as pd
import pytest

from src.attendance import regression_model as rm
from src.attendance import regression_data as rd


FEATURES = [
    "classes_attended",
    "total_classes",
    "assignment_score",
    "previous_attendance"
]

TARGET = "attendance_percentage"


@pytest.fixture
def setup_project(tmp_path, monkeypatch):
    """Create an isolated temporary project for testing."""

    monkeypatch.setattr(rm, "ROOT", tmp_path)
    monkeypatch.setattr(rd, "ROOT", tmp_path)

    config = {
        "dataset": {
            "total_records": 100,
            "random_seed": 42,
            "output_file": "data/attendance/test.csv"
        },
        "model": {
            "test_size": 0.2,
            "random_state": 42,
            "features": FEATURES,
            "target": TARGET
        },
        "benchmark": {
            "report_file": "reports/test_report.json"
        }
    }

    config_path = tmp_path / "configs" / "config.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        json.dumps(config),
        encoding="utf-8"
    )

    rng = np.random.default_rng(42)

    total = rng.integers(60, 150, 100)

    attended = np.array([
        rng.integers(0, value + 1)
        for value in total
    ])

    df = pd.DataFrame({
        "classes_attended": attended,
        "total_classes": total,
        "assignment_score": rng.uniform(35, 100, 100),
        "previous_attendance": rng.uniform(40, 100, 100),
        "attendance_percentage": rng.uniform(30, 100, 100)
    })

    data_path = tmp_path / config["dataset"]["output_file"]
    data_path.parent.mkdir(parents=True)

    df.to_csv(data_path, index=False)

    return tmp_path, config_path, data_path, df


def test_successful_model_training(setup_project):
    root, config, data_path, df = setup_project

    report = rm.train_model(config)

    assert report["records"] == 100
    assert report["training_records"] == 80
    assert report["testing_records"] == 20

    assert report["metrics"]["mse"] >= 0
    assert report["metrics"]["rmse"] >= 0
    assert report["metrics"]["mae"] >= 0

    assert (root / "reports/test_report.json").is_file()


def test_missing_configuration(tmp_path):
    with pytest.raises(FileNotFoundError):
        rm.train_model(tmp_path / "missing.json")


def test_missing_dataset(setup_project):
    root, config, data_path, df = setup_project

    data_path.unlink()

    with pytest.raises(FileNotFoundError):
        rm.train_model(config)


def test_empty_dataset(setup_project):
    root, config, data_path, df = setup_project

    pd.DataFrame(columns=df.columns).to_csv(
        data_path,
        index=False
    )

    with pytest.raises(ValueError, match="empty"):
        rm.train_model(config)


def test_missing_columns(setup_project):
    root, config, data_path, df = setup_project

    df.drop(columns=["assignment_score"]).to_csv(
        data_path,
        index=False
    )

    with pytest.raises(ValueError, match="missing"):
        rm.train_model(config)


def test_non_numeric_values(setup_project):
    root, config, data_path, df = setup_project

    # Convert the column to object before assigning invalid text.
    df = df.astype({"assignment_score": "object"})

    df.loc[0, "assignment_score"] = "invalid"

    df.to_csv(data_path, index=False)

    with pytest.raises(ValueError, match="non-numeric"):
        rm.train_model(config)


def test_invalid_attendance_values(setup_project):
    root, config, data_path, df = setup_project

    df.loc[0, "classes_attended"] = (
        df.loc[0, "total_classes"] + 1
    )

    df.to_csv(data_path, index=False)

    with pytest.raises(ValueError, match="Invalid class"):
        rm.train_model(config)


def test_invalid_target_range(setup_project):
    root, config, data_path, df = setup_project

    df.loc[0, TARGET] = 150

    df.to_csv(data_path, index=False)

    with pytest.raises(ValueError, match="between 0 and 100"):
        rm.train_model(config)


def test_invalid_test_size(setup_project):
    root, config, data_path, df = setup_project

    config_data = json.loads(
        config.read_text(encoding="utf-8")
    )

    config_data["model"]["test_size"] = 1.5

    config.write_text(
        json.dumps(config_data),
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="test_size"):
        rm.train_model(config)


def test_reproducible_dataset_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "ROOT", tmp_path)

    config = {
        "dataset": {
            "total_records": 100,
            "random_seed": 42,
            "output_file": "data/test.csv"
        }
    }

    config_path = tmp_path / "config.json"

    config_path.write_text(
        json.dumps(config),
        encoding="utf-8"
    )

    rd.generate_dataset(config_path)

    first = pd.read_csv(tmp_path / "data/test.csv")

    rd.generate_dataset(config_path)

    second = pd.read_csv(tmp_path / "data/test.csv")

    pd.testing.assert_frame_equal(first, second)


def test_invalid_record_count(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "ROOT", tmp_path)

    config = {
        "dataset": {
            "total_records": 0,
            "random_seed": 42,
            "output_file": "data/test.csv"
        }
    }

    config_path = tmp_path / "config.json"

    config_path.write_text(
        json.dumps(config),
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="positive integer"):
        rd.generate_dataset(config_path)

