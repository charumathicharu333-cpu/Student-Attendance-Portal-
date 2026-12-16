
import numpy as np
import pandas as pd
from pathlib import Path
import time


def generate_dataset(output_path, records=50000, seed=42):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)

    departments = ["CSE", "ECE", "EEE", "IT", "MECH"]
    subjects = ["Python", "Java", "Maths", "DBMS"]
    statuses = ["Present", "Absent", "Late"]

    data = {
        "student_id": np.arange(10001, 10001 + records),
        "department": rng.choice(departments, records),
        "subject": rng.choice(subjects, records),
        "attendance_percentage": rng.normal(80, 12, records).clip(0, 100),
        "study_hours": rng.normal(3, 1.2, records).clip(0, 12),
        "internal_marks": rng.normal(70, 15, records).clip(0, 100),
        "attendance_status": rng.choice(statuses, records),
    }

    df = pd.DataFrame(data)

    # Inject artificial outliers for preprocessing practice.
    df.loc[0:9, "study_hours"] = 100
    df.loc[10:19, "internal_marks"] = 150

    # Inject missing values.
    df.loc[20:69, "attendance_percentage"] = np.nan
    df.loc[70:99, "department"] = None

    # Inject duplicate records.
    df = pd.concat([df, df.iloc[:200]], ignore_index=True)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    elapsed = time.perf_counter() - start

    print("DATASET GENERATION SUCCESSFUL")
    print("Total records:", len(df))
    print("Original records:", records)
    print("Duplicate records added:", 200)
    print("Missing values:", df.isna().sum().sum())
    print("Execution time:", round(elapsed, 4), "seconds")
    print("Records per second:", round(len(df) / elapsed, 2))
    print("Saved to:", output_path)


if __name__ == "__main__":
    generate_dataset("data/attendance/day22_raw.csv")
