
"""Generate a reproducible student feedback sentiment dataset."""

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "sentiment_config.json"

POSITIVE = [
    "I am happy with the teaching quality",
    "The faculty explains every concept clearly",
    "I enjoy attending classes every day",
    "The learning experience is excellent",
    "The attendance portal works perfectly",
    "I am satisfied with the classroom facilities",
    "The teacher provides helpful guidance",
    "The course materials are very useful",
]

NEGATIVE = [
    "I am unhappy with the teaching quality",
    "The faculty explains concepts poorly",
    "I dislike attending classes",
    "The learning experience is terrible",
    "The attendance portal works very slowly",
    "I am dissatisfied with classroom facilities",
    "The teacher provides no helpful guidance",
    "The course materials are confusing",
]

NEUTRAL = [
    "I attended the scheduled class today",
    "The faculty completed the lesson",
    "The attendance portal displays my records",
    "The class started at the scheduled time",
    "I submitted the assignment today",
    "The course contains five subjects",
    "The teacher shared the study materials",
    "The attendance percentage is displayed",
]


def load_config():
    """Load and validate project configuration."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Configuration missing: {CONFIG_PATH}")

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    size = config.get("dataset_size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("dataset_size must be a positive integer")

    if size < 3:
        raise ValueError("dataset_size must be at least 3")

    return config


def generate_dataset(size, random_state):
    """Generate balanced, reproducible student feedback records."""
    if not isinstance(size, int) or isinstance(size, bool) or size < 3:
        raise ValueError("size must be an integer of at least 3")

    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise ValueError("random_state must be an integer")

    templates = {
        "Positive": POSITIVE,
        "Negative": NEGATIVE,
        "Neutral": NEUTRAL,
    }

    records = []

    for index in range(size):
        label = list(templates)[index % 3]
        templates_for_label = templates[label]

        text = templates_for_label[
            (index // 3) % len(templates_for_label)
        ]

        records.append({
            "feedback_id": index + 1,
            "feedback_text": text,
            "sentiment": label,
        })

    dataframe = pd.DataFrame(records)

    return dataframe.sample(
        frac=1,
        random_state=random_state
    ).reset_index(drop=True)


def main():
    """Generate and save the configured dataset."""
    config = load_config()

    dataset = generate_dataset(
        config["dataset_size"],
        config["random_state"],
    )

    output_path = ROOT / config["input_file"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset.to_csv(output_path, index=False)

    print("STUDENT SENTIMENT DATASET GENERATED")
    print("-" * 45)
    print(f"Total records: {len(dataset):,}")
    print("\nSentiment distribution:")
    print(dataset["sentiment"].value_counts().to_string())
    print(f"\nMissing values: {dataset.isna().sum().sum()}")
    print(f"Duplicate IDs: {dataset['feedback_id'].duplicated().sum()}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
