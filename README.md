\# Student Attendance Portal



\## Project Overview

The Student Attendance Portal is a Python-based data processing project designed to generate, validate, clean, and analyze large-scale student attendance records using Pandas and NumPy.



The project processes 45,000 synthetic attendance records and produces a cleaned dataset and performance report.



\## Technologies Used

\- Python 3.11

\- Pandas

\- NumPy

\- JupyterLab

\- Matplotlib

\- Pytest

\- GitHub Actions

\- Bandit



\## Project Features

\- Synthetic attendance data generation

\- Configurable settings using JSON

\- Input validation and error handling

\- Duplicate record removal

\- Missing value handling

\- Attendance data analysis

\- Data visualization

\- Automated unit testing

\- One-command execution

\- Continuous Integration using GitHub Actions



\## Dataset

\- Generated records: 45,225

\- Cleaned records: 45,000

\- Duplicate rows removed: 225

\- Missing values after cleaning: 0

\- Columns: 6



\## Performance Results

| Metric | Result |

|---|---:|

| Original rows | 45,225 |

| Cleaned rows | 45,000 |

| Duplicates removed | 225 |

| Missing values before | 1,270 |

| Missing values after | 0 |

| Memory before | 14.315 MB |

| Memory after | 11.75 MB |

| Execution time | 0.233110 seconds |

| Throughput | 193,041.66 records/sec |



\*Performance reflects one measured run and may vary by machine and system load.\*



\## Project Execution



Activate the Conda environment and run:



```bash

scripts\\run\_project.bat

```



This automatically generates the dataset, preprocesses records, and executes tests.



\## Run Tests



```bash

python -m pytest tests -v

```



\## Jupyter Notebook



Open the notebook:



`notebooks/attendance\_analysis.ipynb`



It includes dataset inspection, attendance statistics, subject analysis, visualizations, and performance reporting.



\## Continuous Integration



GitHub Actions automatically runs the test suite on pushes and pull requests targeting the main branch.



\## Testing

\- Total tests: 14

\- Passed: 14

\- Failed: 0



\## Data Privacy

This project uses synthetic attendance data. No real student personal information is included.



\## Author

Charumathi S



\## License

This project is intended for educational and learning purposes.



