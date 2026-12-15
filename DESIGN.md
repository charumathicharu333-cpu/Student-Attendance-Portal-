# Student Attendance Portal — Design Document

## 1. Architecture Overview

The project follows a modular Python architecture. Each module has a separate responsibility for data generation, validation, preprocessing, numerical calculations, and testing.

The application uses Pandas for data processing and NumPy for efficient vectorized attendance calculations.

## 2. Project Modules

| Module | Responsibility |
|---|---|
| generator.py | Generates synthetic attendance records |
| validation.py | Checks input data and rejects invalid records |
| preprocessing.py | Removes duplicates and handles missing values |
| numpy_engine.py | Performs NumPy vectorized attendance calculations |
| attendance_settings.json | Stores attendance generation and preprocessing settings |
| numpy_settings.json | Stores NumPy calculation settings and thresholds |
| test_attendance.py | Tests attendance validation and preprocessing |
| test_numpy_engine.py | Tests NumPy calculations and input validation |
| attendance_analysis.ipynb | Performs data analysis and visualization |
| run_project.bat | Executes the original workflow |
| run_day21.py | Executes the complete Day 21 workflow and tests |

## 3. Processing Workflow

1. Load attendance configuration settings.
2. Generate synthetic attendance data.
3. Save the raw dataset.
4. Validate required columns and values.
5. Remove exact duplicate rows.
6. Handle missing values.
7. Convert attendance dates.
8. Save the cleaned dataset.
9. Load NumPy configuration settings.
10. Convert attendance statuses into numerical values.
11. Construct the student-subject attendance tensor.
12. Calculate weighted attendance scores.
13. Perform matrix-based calculations.
14. Determine student attendance eligibility.
15. Save NumPy results and benchmark reports.
16. Execute automated tests.

## 4. Data Validation

The validation module checks:

- Input must be a Pandas DataFrame.
- Dataset must not be empty.
- Required columns must exist.
- Record IDs must not be missing or duplicated.
- Student IDs must not be missing.
- Attendance status must be valid.
- Attendance dates must be valid.

## 5. NumPy Calculation Design

The NumPy engine uses vectorized operations to calculate attendance metrics.

### Attendance Status Encoding

| Attendance Status | Numerical Value |
|---|---:|
| Present | 1.0 |
| Late | 0.5 |
| Absent | 0.0 |

### Calculation Process

- Groups records by student and configured subject.
- Creates a three-dimensional attendance tensor.
- Calculates attendance scores using configurable subject weights.
- Applies a transformation matrix.
- Compares attendance percentages against the configured eligibility threshold.
- Generates student-level numerical results.

The configured attendance threshold is 75%.

Unknown subjects are retained in overall attendance calculations but excluded from configured subject-wise calculations.

## 6. Error Handling

The project uses:

- TypeError for incorrect input types.
- ValueError for invalid or incomplete datasets.
- Explicit error checks in the execution script.
- Automated tests for invalid input scenarios.

## 7. Configuration Management

Settings are maintained outside Python source code in:

- `config/attendance_settings.json`
- `config/numpy_settings.json`

This allows record counts, random seeds, attendance weights, thresholds, and file paths to be modified without changing application logic.

## 8. Testing Strategy

Pytest is used to test:

- Valid input datasets
- Empty datasets
- Missing columns
- Duplicate IDs
- Invalid dates and statuses
- Missing values
- NumPy tensor calculations
- Attendance score calculations
- Invalid numerical inputs
- Output and benchmark generation

Latest recorded test result: 30 passed, 0 failed.

## 9. Performance and Benchmarking

The project generates a benchmark report containing:

- Input record count
- Unique student count
- Tensor dimensions
- Average attendance
- Eligible and ineligible student counts
- Execution time
- Processing throughput
- Memory usage
- NumPy version

## 10. Privacy and Security

- Only synthetic student attendance records are generated.
- No real student personal information is required.
- Input validation helps prevent invalid data from entering the calculation pipeline.
- Automated tests verify expected application behavior.

## 11. Future Improvements

- Interactive attendance dashboard
- Student and administrator authentication
- Role-based access control
- Database integration
- Cloud deployment