
"""Secure FLAN-T5 Transformer for attendance summary generation."""

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# Pin the Hugging Face model to a fixed commit.
MODEL_REVISION = "612f19e016da6cdc0817734692bb8ed5da2a8a39"

REQUIRED_COLUMNS = [
    "student_id",
    "subject",
    "status",
    "attendance_date",
    "check_in_time",
]


def build_prompt(record):
    """Build a factual attendance-summary prompt."""
    return (
        "Write one short factual attendance summary using only these details. "
        "Do not add or change any information. "
        f"Student ID: {record['student_id']}. "
        f"Subject: {record['subject']}. "
        f"Attendance status: {record['status']}. "
        f"Date: {record['attendance_date']}. "
        f"Check-in time: {record['check_in_time']}. "
        "Include every detail."
    )


def factual_summary(record):
    """Create a deterministic summary from verified source data."""
    return (
        f"Student {record['student_id']} was marked "
        f"{record['status']} for {record['subject']} "
        f"on {record['attendance_date']}. "
        f"Check-in time: {record['check_in_time']}."
    )


def validate_candidate(candidate, record):
    """Accept model output only when all source values are present."""
    if not isinstance(candidate, str) or not candidate.strip():
        return False

    return all(
        str(record[column]).strip().lower() in candidate.lower()
        for column in REQUIRED_COLUMNS
    )


class AttendanceTransformer:
    """Generate validated attendance summaries using FLAN-T5."""

    def __init__(
        self,
        model_name="google/flan-t5-small",
        cache_dir="E:/huggingface-cache",
        device="cpu",
        max_input_length=96,
        max_new_tokens=48,
    ):
        if device not in ("cpu", "cuda"):
            raise ValueError("Device must be 'cpu' or 'cuda'.")

        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA device requested but CUDA is unavailable.")

        if max_input_length <= 0 or max_new_tokens <= 0:
            raise ValueError("Token lengths must be positive.")

        self.device = torch.device(device)
        self.max_input_length = max_input_length
        self.max_new_tokens = max_new_tokens

        try:
            print(f"Loading model: {model_name}")
            print("Loading tokenizer...")

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                revision=MODEL_REVISION,
            )

            print("Loading model...")

            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                revision=MODEL_REVISION,
            )

            self.model.to(self.device)
            self.model.eval()

            print(f"Transformer loaded on {self.device}.")

        except Exception as exc:
            raise RuntimeError(
                f"Unable to load Transformer model: {exc}"
            ) from exc

    def generate_batch(self, prompts):
        """Generate raw model candidates for a batch of prompts."""
        if not prompts:
            return []

        if not isinstance(prompts, list):
            raise ValueError("Prompts must be provided as a list.")

        encoded = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_input_length,
            return_tensors="pt",
        )

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        with torch.inference_mode():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                num_beams=1,
                do_sample=False,
            )

        return self.tokenizer.batch_decode(
            generated,
            skip_special_tokens=True,
        )

    def generate_summaries(self, records, batch_size=32):
        """Generate summaries with validation and factual fallback."""
        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero.")

        if not isinstance(records, pd.DataFrame):
            raise ValueError("Records must be a pandas DataFrame.")

        missing_columns = [
            column
            for column in REQUIRED_COLUMNS
            if column not in records.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        if records.empty:
            return []

        if records[REQUIRED_COLUMNS].isnull().any().any():
            raise ValueError("Input records contain nulls.")

        summaries = []

        for start in range(0, len(records), batch_size):
            batch = records.iloc[start:start + batch_size]

            prompts = [
                build_prompt(record)
                for record in batch.to_dict(orient="records")
            ]

            candidates = self.generate_batch(prompts)

            if len(candidates) != len(batch):
                raise RuntimeError(
                    "Model output count mismatch: "
                    f"expected {len(batch)}, received {len(candidates)}."
                )

            for candidate, record in zip(
                candidates,
                batch.to_dict(orient="records"),
            ):
                if validate_candidate(candidate, record):
                    summaries.append(candidate.strip())
                else:
                    summaries.append(factual_summary(record))

        if len(summaries) != len(records):
            raise RuntimeError(
                "Final summary count does not match input record count."
            )

        return summaries
