
"""Day 22 Task 2: Exploratory data visualization pipeline."""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "visualization_settings.json"


def load_settings(config_path=CONFIG_PATH):
    """Load and validate external visualization settings."""
    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    required = [
        "input_file",
        "expected_records",
        "required_columns",
        "numerical_columns",
        "output_directory",
        "report_file",
        "image_dpi",
        "chart_names",
    ]

    missing = [key for key in required if key not in settings]

    if missing:
        raise ValueError(
            f"Missing configuration keys: {missing}"
        )

    if not isinstance(settings["expected_records"], int):
        raise ValueError("expected_records must be an integer.")

    if settings["expected_records"] <= 0:
        raise ValueError("expected_records must be positive.")

    if not isinstance(settings["image_dpi"], int):
        raise ValueError("image_dpi must be an integer.")

    if settings["image_dpi"] <= 0:
        raise ValueError("image_dpi must be positive.")

    if len(settings["chart_names"]) != 4:
        raise ValueError("Exactly four chart names are required.")

    if not settings["numerical_columns"]:
        raise ValueError("Numerical columns cannot be empty.")

    return settings


def load_dataset(settings):
    """Load exactly the configured records and handle missing values."""
    input_path = ROOT / settings["input_file"]

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    frame = pd.read_csv(input_path)

    if frame.empty:
        raise ValueError("Input dataset is empty.")

    missing_columns = (
        set(settings["required_columns"]) - set(frame.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    expected = settings["expected_records"]

    if len(frame) < expected:
        raise ValueError(
            f"Expected at least {expected} records; found {len(frame)}."
        )

    if len(frame) > expected and not settings.get(
        "allow_extra_input_records", False
    ):
        raise ValueError(
            "Input contains more records than configured."
        )

    # Select exactly the configured number of records.
    frame = frame.iloc[:expected].copy()

    # Numerical missing-value handling.
    numerical_imputed = {}

    for column in settings["numerical_columns"]:
        original = frame[column]
        numeric = pd.to_numeric(original, errors="coerce")

        invalid_values = original.notna() & numeric.isna()

        if invalid_values.any():
            raise ValueError(
                f"Invalid numerical values: {column}"
            )

        missing_count = int(numeric.isna().sum())

        if missing_count:
            if numeric.notna().sum() == 0:
                raise ValueError(
                    f"All values are missing: {column}"
                )

            median_value = numeric.median()
            numeric = numeric.fillna(median_value)

        if not np.isfinite(numeric).all():
            raise ValueError(
                f"Non-finite numerical values: {column}"
            )

        frame[column] = numeric
        numerical_imputed[column] = missing_count

    # Attendance percentage validation.
    if not frame["attendance_percentage"].between(
        settings.get("attendance_min", 0),
        settings.get("attendance_max", 100)
    ).all():
        raise ValueError(
            "Attendance percentage is outside valid limits."
        )

    # Internal marks validation.
    if not frame["internal_marks"].between(
        settings.get("marks_min", 0),
        settings.get("marks_max", 150)
    ).all():
        raise ValueError(
            "Internal marks are outside valid limits."
        )

    # Study hours validation.
    if (frame["study_hours"] < 0).any():
        raise ValueError(
            "Study hours cannot be negative."
        )

    # Student ID validation.
    if frame["student_id"].isna().any():
        raise ValueError(
            "Student IDs cannot be missing."
        )

    # Categorical missing-value handling.
    categorical_columns = [
        "department",
        "subject",
        "attendance_status"
    ]

    categorical_imputed = {}

    for column in categorical_columns:
        missing_count = int(frame[column].isna().sum())

        if missing_count:
            frame[column] = frame[column].fillna("Unknown")

        categorical_imputed[column] = missing_count

    frame.attrs["numerical_imputed"] = numerical_imputed
    frame.attrs["categorical_imputed"] = categorical_imputed

    return frame


def create_visualizations(frame, settings):
    """Generate four exploratory data visualizations."""
    output_dir = ROOT / settings["output_directory"]
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    numerical = frame[settings["numerical_columns"]]

    width = settings.get("figure_width", 12)
    height = settings.get("figure_height", 8)
    dpi = settings["image_dpi"]

    chart_paths = []

    # Chart 1: Correlation heatmap.
    fig, ax = plt.subplots(figsize=(width, height))

    correlation = numerical.corr()

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        center=0,
        fmt=".2f",
        ax=ax
    )

    ax.set_title("Student Feature Correlation Heatmap")

    fig.tight_layout()

    path = output_dir / settings["chart_names"][0]
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    chart_paths.append(path)

    # Chart 2: Department and subject attendance heatmap.
    fig, ax = plt.subplots(figsize=(width, height))

    pivot = frame.pivot_table(
        index="department",
        columns="subject",
        values="attendance_percentage",
        aggfunc="mean"
    )

    sns.heatmap(
        pivot,
        annot=True,
        cmap="YlGnBu",
        fmt=".1f",
        ax=ax
    )

    ax.set_title(
        "Average Attendance by Department and Subject"
    )
    ax.set_xlabel("Subject")
    ax.set_ylabel("Department")

    fig.tight_layout()

    path = output_dir / settings["chart_names"][1]
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    chart_paths.append(path)

    # Chart 3: Attendance distribution.
    fig, ax = plt.subplots(figsize=(width, height))

    sns.histplot(
        data=frame,
        x="attendance_percentage",
        bins=30,
        kde=True,
        stat="density",
        ax=ax
    )

    ax.set_title("Student Attendance Distribution")
    ax.set_xlabel("Attendance Percentage")
    ax.set_ylabel("Density")

    fig.tight_layout()

    path = output_dir / settings["chart_names"][2]
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    chart_paths.append(path)

    # Chart 4: Attendance versus internal marks.
    fig, ax = plt.subplots(figsize=(width, height))

    sns.regplot(
        data=frame,
        x="attendance_percentage",
        y="internal_marks",
        scatter_kws={"alpha": 0.12, "s": 12},
        line_kws={"color": "red"},
        ax=ax
    )

    ax.set_title("Attendance vs Internal Marks")
    ax.set_xlabel("Attendance Percentage")
    ax.set_ylabel("Internal Marks")

    fig.tight_layout()

    path = output_dir / settings["chart_names"][3]
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    chart_paths.append(path)

    return [
        str(path.relative_to(ROOT))
        for path in chart_paths
    ]


def run_visualization(config_path=CONFIG_PATH):
    """Execute visualization pipeline and save benchmark report."""
    start = time.perf_counter()

    settings = load_settings(config_path)

    frame = load_dataset(settings)

    charts = create_visualizations(frame, settings)

    elapsed = time.perf_counter() - start

    records = len(frame)

    if elapsed <= 0:
        raise RuntimeError(
            "Invalid benchmark duration."
        )

    numerical_imputed = frame.attrs.get(
        "numerical_imputed", {}
    )

    categorical_imputed = frame.attrs.get(
        "categorical_imputed", {}
    )

    all_imputed = {
        **numerical_imputed,
        **categorical_imputed
    }

    total_imputed = sum(all_imputed.values())

    report = {
        "project": settings.get(
            "project", "Student Attendance Portal"
        ),
        "task": settings.get(
            "task", "Day 22 Task 2 Exploratory Data Visualizations"
        ),
        "records_processed": records,
        "input_file": settings["input_file"],
        "missing_values_imputed": all_imputed,
        "total_values_imputed": total_imputed,
        "charts_generated": charts,
        "charts_count": len(charts),
        "execution_time_seconds": round(elapsed, 6),
        "records_per_second": round(
            records / elapsed, 2
        ),
        "status": "success"
    }

    report_path = ROOT / settings["report_file"]
    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nDAY 22 TASK 2 COMPLETED")
    print("=" * 50)
    print(f"Records processed: {records:,}")
    print(f"Missing values imputed: {total_imputed}")
    print(f"Imputation details: {all_imputed}")
    print(f"Charts generated: {len(charts)}")

    for chart in charts:
        print(f"  - {chart}")

    print(f"Execution time: {elapsed:.4f} seconds")
    print(
        f"Throughput: {records / elapsed:,.2f} records/second"
    )
    print(f"Benchmark: {report_path.relative_to(ROOT)}")
    print("Status: SUCCESS")

    return report


if __name__ == "__main__":
    run_visualization()
