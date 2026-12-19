# Student Attendance Portal

A Python-based Student Attendance Portal that generates, cleans, analyzes, and processes synthetic student attendance records using Pandas and NumPy.

## Project Features

- Synthetic attendance data generation
- Data validation
- Duplicate record removal
- Missing value handling
- Attendance data analysis
- NumPy vectorized attendance calculations
- Subject-wise attendance analysis
- Attendance eligibility calculation
- Performance benchmarking
- Data visualization using Jupyter Notebook
- Automated unit testing using Pytest
- One-command pipeline execution
- Continuous Integration using GitHub Actions

## Technologies Used

- Python 3.11
- Pandas
- NumPy
- Matplotlib
- JupyterLab
- Pytest
- Git and GitHub
- GitHub Actions

## Dataset

The project generates synthetic student attendance records.

| Metric | Result |
|---|---:|
| Generated records | 45,225 |
| Cleaned records | 45,000 |
| Duplicate rows removed | 225 |
| Missing values before cleaning | 1,270 |
| Missing values after cleaning | 0 |
| Configured subjects | 4 |
| Unique students | 4,999 |

## NumPy Attendance Analysis

The NumPy engine performs vectorized calculations on attendance records.

- Converts attendance statuses into numerical values.
- Calculates overall attendance scores.
- Performs subject-wise attendance calculations.
- Applies configurable attendance weights.
- Calculates eligibility using a 75% threshold.
- Uses NumPy matrix operations for transformed metrics.

### Latest Recorded Results

| Metric | Result |
|---|---:|
| Average attendance | 80.1% |
| Eligible students | 3,619 |
| Ineligible students | 1,380 |
| Tensor shape | 4,999 × 4 × 3 |
| NumPy execution time | 0.041003 seconds |
| NumPy throughput | 1,097,467.29 records/sec |
| Input memory | 14.282 MB |
| Output memory | 0.696 MB |

*Performance reflects a measured run and may vary depending on hardware and system load.*

## Project Structure

```text
Student-Attendance-Portal/
│
├── config/
│   ├── attendance_settings.json
│   └── numpy_settings.json
│
├── data/
│   └── attendance/
│       ├── attendance.csv
│       ├── cleaned_attendance.csv
│       └── numpy_results.csv
│
├── notebooks/
│   └── attendance_analysis.ipynb
│
├── reports/
│   ├── attendance_report.json
│   └── numpy_benchmark.json
│
├── scripts/
│   ├── run_project.bat
│   └── run_day21.py
│
├── src/
│   └── attendance/
│       ├── generator.py
│       ├── validation.py
│       ├── preprocessing.py
│       └── numpy_engine.py
│
├── tests/
│   ├── test_attendance.py
│   └── test_numpy_engine.py
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── DESIGN.md
├── TRADE_OFFS.md
├── requirements.txt
└── README.md
```

## Environment Setup

Activate the project Conda environment:

```cmd
conda activate E:\conda-envs\attendance-day21
```

Install dependencies if required:

```cmd
python -m pip install -r requirements.txt
```

## Run the Complete Day 21 Pipeline

From the project root directory, execute:

```cmd
python scripts\run_day21.py
```

This automatically:

1. Generates synthetic attendance records.
2. Preprocesses and cleans the dataset.
3. Removes duplicate records.
4. Handles missing values.
5. Runs NumPy vector calculations.
6. Generates attendance results and benchmark reports.
7. Executes the automated test suite.

## Run Individual Tests

```cmd
python -m pytest tests -v
```

Latest recorded test result:

- Total tests: 30
- Passed: 30
- Failed: 0

## Run the Original Project Workflow

The original batch workflow is also available:

```cmd
scripts\run_project.bat
```

## Jupyter Notebook

Open:

```text
notebooks/attendance_analysis.ipynb
```

The notebook includes dataset inspection, attendance statistics, subject analysis, visualizations, and performance reporting.

## Continuous Integration

GitHub Actions runs the automated test suite when code is pushed to or a pull request targets the `main` branch.

## Security and Data Privacy

- Uses synthetic attendance records.
- Does not require real student personal information.
- Includes input validation and automated tests.
- Bandit reported no findings at the medium-or-higher severity threshold in the latest recorded scan.

## Future Improvements

- Interactive attendance dashboard
- Student and administrator authentication
- Role-based access control
- Database integration
- Cloud deployment

## Author

Charumathi S

## License

This project is intended for educational and learning purposes.



## Day 23 – Student Feedback Sentiment Classification

### Overview
Implemented an advanced sentiment classification system using
TF-IDF and Linear Support Vector Machine (LinearSVC).

The system classifies student feedback into:
- Positive
- Negative
- Neutral

### Dataset
- Total records: 55,000
- Training records: 44,000
- Testing records: 11,000
- Missing values: 0
- Duplicate IDs: 0

### Model
- Algorithm: LinearSVC
- Feature extraction: TF-IDF
- N-grams: Unigrams and bigrams
- Maximum features: 20,000

### Performance
| Metric | Result |
|---|---:|
| Accuracy | 100.00% |
| Training time | 3.899338 seconds |
| Prediction time | 0.148913 seconds |
| Total execution time | 4.478401 seconds |
| Test cases passed | 23/23 |

Note: The dataset is synthetic and contains repeated templates.
The accuracy is not representative of real-world generalization.

### Generated Files
- data/sentiment/student_feedback.csv
- models/sentiment/svm_sentiment_model.joblib
- outputs/sentiment/sentiment_predictions.csv
- reports/sentiment_benchmark.json

### Run the Project
```cmd
python -m src.attendance.sentiment_data
python -m src.attendance.sentiment_model
```

### Run Tests
```cmd
python -m pytest tests/test_sentiment.py -v
```

### Technologies
Python, Pandas, NumPy, Scikit-learn, TF-IDF,
LinearSVC, Joblib, Pytest.


## Day 24 – PyTorch MLP for MNIST Classification

Implemented a Multi-Layer Perceptron (MLP) using PyTorch to classify handwritten digits from the MNIST dataset.

### Features
- Loads 60,000 training and 10,000 testing images.
- Uses a neural network with two hidden layers (128 and 64 neurons).
- Trains using Adam optimizer and CrossEntropyLoss.
- Evaluates model accuracy and training performance.
- Saves the trained model and benchmark report.
- Uses CPU-based training.

### Results
- Test Accuracy: 97.25%
- Training Time: 47.00 seconds
- Total Pipeline Time: 48.20 seconds
- Model Parameters: 109,386
- Unit Tests: 12 passed
- Full Project Tests: 95 passed

### Run
```bash
python -m src.attendance.run_mlp

 

## Day 24 – Hugging Face Transformer Attendance Summary Generation

### Overview

Implemented an attendance summary generation pipeline using the Hugging Face FLAN-T5-small sequence-to-sequence Transformer model.

### Features

- Processes 60,000 attendance records.
- Uses the FLAN-T5-small model.
- Generates attendance summary candidates in batches.
- Validates generated summaries against original attendance details.
- Uses factual fallback summaries when model output is invalid.
- Supports CPU inference.
- Uses configurable model and pipeline settings.
- Pins the Hugging Face model revision for safer reproducibility.
- Saves generated summaries and benchmark results.

### Dataset Results

| Metric | Result |
|---|---:|
| Total records processed | 60,000 |
| Unique students | 4,999 |
| Missing values | 0 |
| Empty final summaries | 0 |
| Batch size | 32 |
| Model | google/flan-t5-small |
| Device | CPU |

### Performance

| Metric | Result |
|---|---:|
| Model loading time | 2.26 seconds |
| Generation time | 49,399.45 seconds |
| Total pipeline time | 49,402.14 seconds |
| Throughput | 1.21 records/second |

*Performance was measured on CPU. Final summaries include validated model candidates and factual fallback summaries where required.*

### Generated Files

- `data/attendance/transformer_outputs.csv`
- `reports/transformer_benchmark.json`
- `configs/transformer_config.json`

### Run the Transformer Pipeline

```cmd
scripts\run_transformer.bat
```

### Run Transformer Tests

```cmd
pytest tests\test_transformer.py -v
```

### Full Project Tests

```cmd
pytest -v
```

### Security Scan

```cmd
python -m bandit -r src -ll
```

### Validation Results

- Transformer unit tests: 15 passed.
- Full project tests: 110 passed.
- Bandit security findings: 0.

### Technologies

Python, PyTorch, Hugging Face Transformers, FLAN-T5, SentencePiece, Pandas, Pytest, Bandit.

