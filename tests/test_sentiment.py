
"""Tests for the Day 23 sentiment classification pipeline."""

import json

import pandas as pd
import pytest

from src.attendance.sentiment_data import generate_dataset
from src.attendance.sentiment_model import (
    build_pipeline,
    load_config,
    load_dataset,
)


def test_generate_exactly_55000_records():
    df = generate_dataset(55000, 42)
    assert len(df) == 55000


def test_generate_balanced_classes():
    df = generate_dataset(55000, 42)
    counts = df["sentiment"].value_counts()
    assert set(counts.index) == {"Positive", "Negative", "Neutral"}
    assert max(counts) - min(counts) <= 1


def test_dataset_has_no_missing_values():
    df = generate_dataset(55000, 42)
    assert df.isna().sum().sum() == 0


def test_dataset_ids_are_unique():
    df = generate_dataset(55000, 42)
    assert df["feedback_id"].is_unique


def test_dataset_reproducibility():
    first = generate_dataset(100, 42)
    second = generate_dataset(100, 42)
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("size", [0, 1, 2, -10, True])
def test_invalid_dataset_size(size):
    with pytest.raises(ValueError):
        generate_dataset(size, 42)


def test_invalid_random_state():
    with pytest.raises(ValueError):
        generate_dataset(100, "invalid")


def test_load_valid_dataset(tmp_path):
    path = tmp_path / "valid.csv"
    df = pd.DataFrame({
        "feedback_id": [1, 2, 3],
        "feedback_text": ["Good class", "Bad class", "Normal class"],
        "sentiment": ["Positive", "Negative", "Neutral"],
    })
    df.to_csv(path, index=False)

    result = load_dataset(path)
    assert len(result) == 3


def test_missing_dataset_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_empty_dataset(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text(
        "feedback_id,feedback_text,sentiment\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_dataset(path)


def test_missing_required_column(tmp_path):
    path = tmp_path / "missing_column.csv"
    pd.DataFrame({
        "feedback_id": [1],
        "feedback_text": ["Good class"],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_dataset(path)


def test_missing_values_rejected(tmp_path):
    path = tmp_path / "missing_values.csv"
    pd.DataFrame({
        "feedback_id": [1, 2],
        "feedback_text": ["Good class", None],
        "sentiment": ["Positive", "Negative"],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_dataset(path)


def test_duplicate_ids_rejected(tmp_path):
    path = tmp_path / "duplicates.csv"
    pd.DataFrame({
        "feedback_id": [1, 1],
        "feedback_text": ["Good class", "Bad class"],
        "sentiment": ["Positive", "Negative"],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_dataset(path)


def test_empty_feedback_rejected(tmp_path):
    path = tmp_path / "empty_feedback.csv"
    pd.DataFrame({
        "feedback_id": [1, 2],
        "feedback_text": ["Good class", "   "],
        "sentiment": ["Positive", "Negative"],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_dataset(path)


def test_invalid_feedback_ids_rejected(tmp_path):
    path = tmp_path / "invalid_ids.csv"
    pd.DataFrame({
        "feedback_id": [0, 2],
        "feedback_text": ["Good class", "Bad class"],
        "sentiment": ["Positive", "Negative"],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_dataset(path)


def test_single_class_rejected(tmp_path):
    path = tmp_path / "single_class.csv"
    pd.DataFrame({
        "feedback_id": [1, 2],
        "feedback_text": ["Good class", "Excellent class"],
        "sentiment": ["Positive", "Positive"],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_dataset(path)


def test_build_pipeline():
    config = {
        "max_features": 1000,
        "ngram_range": [1, 2],
        "min_df": 1,
        "max_iter": 1000,
        "random_state": 42,
    }

    model = build_pipeline(config)

    assert "tfidf" in model.named_steps
    assert "classifier" in model.named_steps


def test_pipeline_predicts_three_sentiments():
    config = {
        "max_features": 1000,
        "ngram_range": [1, 2],
        "min_df": 1,
        "max_iter": 1000,
        "random_state": 42,
    }

    texts = [
        "I love the excellent class",
        "I hate the terrible class",
        "The class is scheduled today",
    ]
    labels = ["Positive", "Negative", "Neutral"]

    model = build_pipeline(config)
    model.fit(texts, labels)

    predictions = model.predict(texts)

    assert list(predictions) == labels


def test_config_is_valid():
    config = load_config()
    assert config["dataset_size"] == 55000
    assert config["model"] == "LinearSVC"
