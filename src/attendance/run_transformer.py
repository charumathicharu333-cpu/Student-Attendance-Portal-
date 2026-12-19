
"""Run the Day 24 attendance Transformer pipeline."""

import json
import time
from pathlib import Path

import pandas as pd
import torch
import transformers

from src.attendance.transformer_data import prepare_dataset, load_config
from src.attendance.transformer_model import AttendanceTransformer


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    pipeline_start = time.perf_counter()

    config = load_config()

    print("\nDAY 24 - TRANSFORMER ATTENDANCE PIPELINE")
    print("---------------------------------------")

    # Prepare the 60,000-record dataset.
    data_start = time.perf_counter()
    records = prepare_dataset()
    data_seconds = time.perf_counter() - data_start

    print(f"Prepared records: {len(records):,}")

    # Load the pretrained Transformer.
    model_start = time.perf_counter()

    print(f"Loading model: {config['model_name']}")
    print("First run may download the model. Please wait.")

    transformer = AttendanceTransformer(
        model_name=config["model_name"],
        cache_dir=config["cache_dir"],
        device=config["device"],
        max_input_length=config["max_input_length"],
        max_new_tokens=config["max_new_tokens"],
        num_beams=config["num_beams"],
    )

    model_load_seconds = time.perf_counter() - model_start
    print(f"Model loading completed: {model_load_seconds:.2f} seconds")

    # Generate attendance summaries.
    generation_start = time.perf_counter()

    records["generated_summary"] = transformer.generate_summaries(
        records,
        batch_size=config["batch_size"],
    )

    generation_seconds = time.perf_counter() - generation_start

    if records["generated_summary"].isna().any():
        raise ValueError("Generated summaries contain missing values.")

    if (records["generated_summary"].str.len() == 0).any():
        raise ValueError("Some generated summaries are empty.")

    # Save generated output.
    output_path = ROOT / config["output_file"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(output_path, index=False)

    total_seconds = time.perf_counter() - pipeline_start

    # Create benchmark report.
    report = {
        "task": "Day 24 Transformer attendance summary generation",
        "model": config["model_name"],
        "device": config["device"],
        "records_processed": int(len(records)),
        "unique_students": int(records["student_id"].nunique()),
        "batch_size": int(config["batch_size"]),
        "max_new_tokens": int(config["max_new_tokens"]),
        "data_preparation_seconds": round(data_seconds, 3),
        "model_loading_seconds": round(model_load_seconds, 3),
        "generation_seconds": round(generation_seconds, 3),
        "total_pipeline_seconds": round(total_seconds, 3),
        "records_per_second": round(
            len(records) / generation_seconds, 2
        ) if generation_seconds > 0 else 0,
        "generated_summaries": int(records["generated_summary"].notna().sum()),
        "empty_summaries": int(
            (records["generated_summary"].str.strip() == "").sum()
        ),
        "status_distribution": {
            str(key): int(value)
            for key, value in records["status"].value_counts().items()
        },
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }

    report_path = ROOT / config["report_file"]
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nTRANSFORMER PIPELINE COMPLETED")
    print("---------------------------------------")
    print(f"Records processed: {len(records):,}")
    print(f"Generated summaries: {report['generated_summaries']:,}")
    print(f"Generation time: {generation_seconds:.2f} seconds")
    print(f"Total pipeline time: {total_seconds:.2f} seconds")
    print(f"Output CSV: {output_path}")
    print(f"Benchmark report: {report_path}")


if __name__ == "__main__":
    main()

"""Run the Day 24 attendance Transformer pipeline."""

import json
import time
from pathlib import Path

import pandas as pd
import torch
import transformers

from src.attendance.transformer_data import prepare_dataset, load_config
from src.attendance.transformer_model import AttendanceTransformer


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    pipeline_start = time.perf_counter()

    config = load_config()

    print("\nDAY 24 - TRANSFORMER ATTENDANCE PIPELINE")
    print("---------------------------------------")

    # Prepare the 60,000-record dataset.
    data_start = time.perf_counter()
    records = prepare_dataset()
    data_seconds = time.perf_counter() - data_start

    print(f"Prepared records: {len(records):,}")

    # Load the pretrained Transformer.
    model_start = time.perf_counter()

    print(f"Loading model: {config['model_name']}")
    print("First run may download the model. Please wait.")

    transformer = AttendanceTransformer(
        model_name=config["model_name"],
        cache_dir=config["cache_dir"],
        device=config["device"],
        max_input_length=config["max_input_length"],
        max_new_tokens=config["max_new_tokens"],
        num_beams=config["num_beams"],
    )

    model_load_seconds = time.perf_counter() - model_start
    print(f"Model loading completed: {model_load_seconds:.2f} seconds")

    # Generate attendance summaries.
    generation_start = time.perf_counter()

    records["generated_summary"] = transformer.generate_summaries(
        records,
        batch_size=config["batch_size"],
    )

    generation_seconds = time.perf_counter() - generation_start

    if records["generated_summary"].isna().any():
        raise ValueError("Generated summaries contain missing values.")

    if (records["generated_summary"].str.len() == 0).any():
        raise ValueError("Some generated summaries are empty.")

    # Save generated output.
    output_path = ROOT / config["output_file"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(output_path, index=False)

    total_seconds = time.perf_counter() - pipeline_start

    # Create benchmark report.
    report = {
        "task": "Day 24 Transformer attendance summary generation",
        "model": config["model_name"],
        "device": config["device"],
        "records_processed": int(len(records)),
        "unique_students": int(records["student_id"].nunique()),
        "batch_size": int(config["batch_size"]),
        "max_new_tokens": int(config["max_new_tokens"]),
        "data_preparation_seconds": round(data_seconds, 3),
        "model_loading_seconds": round(model_load_seconds, 3),
        "generation_seconds": round(generation_seconds, 3),
        "total_pipeline_seconds": round(total_seconds, 3),
        "records_per_second": round(
            len(records) / generation_seconds, 2
        ) if generation_seconds > 0 else 0,
        "generated_summaries": int(records["generated_summary"].notna().sum()),
        "empty_summaries": int(
            (records["generated_summary"].str.strip() == "").sum()
        ),
        "status_distribution": {
            str(key): int(value)
            for key, value in records["status"].value_counts().items()
        },
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }

    report_path = ROOT / config["report_file"]
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nTRANSFORMER PIPELINE COMPLETED")
    print("---------------------------------------")
    print(f"Records processed: {len(records):,}")
    print(f"Generated summaries: {report['generated_summaries']:,}")
    print(f"Generation time: {generation_seconds:.2f} seconds")
    print(f"Total pipeline time: {total_seconds:.2f} seconds")
    print(f"Output CSV: {output_path}")
    print(f"Benchmark report: {report_path}")


if __name__ == "__main__":
    main()
