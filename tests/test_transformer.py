
"""Tests for Day 24 Transformer attendance generation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import pytest

from src.attendance.transformer_model import (
    REQUIRED_COLUMNS,
    AttendanceTransformer,
    build_prompt,
    factual_summary,
    validate_candidate,
)


@pytest.fixture
def sample_record():
    return {
        "student_id": "STU1001",
        "subject": "Mathematics",
        "status": "Present",
        "attendance_date": "2026-12-18",
        "check_in_time": "08:30",
    }


@pytest.fixture
def sample_dataframe(sample_record):
    return pd.DataFrame([sample_record])


def test_required_columns():
    assert "student_id" in REQUIRED_COLUMNS
    assert "subject" in REQUIRED_COLUMNS
    assert "status" in REQUIRED_COLUMNS


def test_build_prompt_contains_attendance_details(sample_record):
    prompt = build_prompt(sample_record)

    assert "STU1001" in prompt
    assert "Mathematics" in prompt
    assert "Present" in prompt
    assert "2026-12-18" in prompt
    assert "08:30" in prompt


def test_factual_summary_contains_all_details(sample_record):
    summary = factual_summary(sample_record)

    for value in sample_record.values():
        assert str(value) in summary


def test_valid_candidate(sample_record):
    candidate = (
        "Student STU1001 was marked Present for Mathematics "
        "on 2026-12-18. Check-in time: 08:30."
    )

    assert validate_candidate(candidate, sample_record)


def test_invalid_candidate_rejected(sample_record):
    assert not validate_candidate(
        "Students should attend Mathematics classes.",
        sample_record,
    )


def test_empty_candidate_rejected(sample_record):
    assert not validate_candidate("", sample_record)
    assert not validate_candidate(None, sample_record)


def test_empty_prompt_batch():
    model = object.__new__(AttendanceTransformer)

    assert model.generate_batch([]) == []


def test_empty_records_return_empty_list():
    model = object.__new__(AttendanceTransformer)

    empty = pd.DataFrame(columns=REQUIRED_COLUMNS)

    assert model.generate_summaries(empty) == []


def test_invalid_batch_size(sample_dataframe):
    model = object.__new__(AttendanceTransformer)

    with pytest.raises(ValueError):
        model.generate_summaries(sample_dataframe, batch_size=0)


def test_missing_required_column():
    model = object.__new__(AttendanceTransformer)

    incomplete = pd.DataFrame({
        "student_id": ["STU1001"],
        "subject": ["Mathematics"],
    })

    with pytest.raises(ValueError, match="Missing columns"):
        model.generate_summaries(incomplete)


def test_missing_values_rejected(sample_dataframe):
    model = object.__new__(AttendanceTransformer)

    sample_dataframe.loc[0, "student_id"] = None

    with pytest.raises(ValueError, match="nulls"):
        model.generate_summaries(sample_dataframe)


def test_generate_summaries_uses_factual_fallback(
    sample_dataframe,
    sample_record,
):
    model = object.__new__(AttendanceTransformer)

    model.generate_batch = lambda prompts: [
        "Unrelated and incorrect model output."
    ]

    result = model.generate_summaries(
        sample_dataframe,
        batch_size=1,
    )

    assert len(result) == 1
    assert result[0] == factual_summary(sample_record)


def test_generate_summaries_accepts_valid_candidate(
    sample_dataframe,
):
    model = object.__new__(AttendanceTransformer)

    candidate = (
        "Student STU1001 was marked Present for Mathematics "
        "on 2026-12-18. Check-in time: 08:30."
    )

    model.generate_batch = lambda prompts: [candidate]

    result = model.generate_summaries(
        sample_dataframe,
        batch_size=1,
    )

    assert result == [candidate]


def test_model_output_count_mismatch(sample_dataframe):
    model = object.__new__(AttendanceTransformer)

    model.generate_batch = lambda prompts: []

    with pytest.raises(RuntimeError, match="output count mismatch"):
        model.generate_summaries(sample_dataframe, batch_size=1)


def test_invalid_device_rejected():
    with pytest.raises(ValueError, match="Device"):
        AttendanceTransformer(
            model_name="unused",
            cache_dir="unused",
            device="invalid",
        )
