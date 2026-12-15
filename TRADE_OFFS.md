# Student Attendance Portal — Trade-Off Analysis

## 1. Project Overview

The Student Attendance Portal processes 45,000 synthetic student attendance records using Python, Pandas, and NumPy.

The project includes data generation, preprocessing, duplicate removal, missing-value handling, vectorized attendance calculations, performance benchmarking, and automated testing.

## 2. Technical Trade-Offs

| Decision | Advantage | Trade-Off |
|---|---|---|
| Pandas | Easy data cleaning and analysis | Uses memory for datasets |
| NumPy | Fast vectorized numerical operations | Requires array-oriented thinking |
| CSV storage | Simple and portable | Less suitable for concurrent database updates |
| JSON configuration | Easy to modify settings | Requires configuration validation |
| Synthetic data | Safe for educational testing | Does not represent real student behavior |
| Local processing | No cloud infrastructure required | Limited to local machine resources |
| Pytest | Repeatable automated testing | Requires maintaining test cases |

## 3. Performance Measurements

### Data Preprocessing

Results from the recorded preprocessing benchmark:

- Original rows: 45,225
- Cleaned rows: 45,000
- Duplicate rows removed: 225
- Missing values before cleaning: 1,270
- Missing values after cleaning: 0
- Memory before: 14.315 MB
- Memory after: 11.75 MB
- Execution time: 0.233110 seconds
- Throughput: 193,041.66 records per second

### NumPy Vector Calculations

Results from the latest successful Day 21 automation run:

- Input records: 45,000
- Unique students: 4,999
- Configured subjects: 4
- Unknown subject records: 455
- Tensor shape: 4,999 × 4 × 3
- Average attendance: 80.1%
- Eligible students: 3,619
- Ineligible students: 1,380
- NumPy execution time: 0.041003 seconds
- Throughput: 1,097,467.29 records per second
- Input memory: 14.282 MB
- Output memory: 0.696 MB

These are measured results from individual runs. Execution time and throughput may vary depending on hardware and system load.

## 4. Data Quality Decisions

- Missing subjects are replaced with `Unknown`.
- Missing check-in times are replaced with `Unknown`.
- Exact duplicate rows are removed before validation.
- Attendance statuses are converted into numerical values for NumPy calculations.
- Unknown subjects are excluded from configured subject-wise calculations but remain part of overall attendance calculations.

These decisions preserve usable attendance records while maintaining consistent numerical calculations.

## 5. Scalability Considerations

The current implementation processes 45,000 records locally using Pandas and NumPy.

Possible future improvements include:

- Chunk-based CSV processing
- Database storage
- Distributed processing
- Cloud-based data pipelines
- Attendance dashboard
- Role-based access control
- Cloud deployment

## 6. Limitations

- Attendance records are synthetic.
- No live student authentication is implemented.
- CSV is used instead of a production database.
- The project does not currently include a web dashboard.
- Role-based access control is not implemented.
- Performance measurements depend on the execution environment.

## 7. Conclusion

The selected architecture provides a modular and testable solution for processing 45,000 attendance records.

Pandas supports data cleaning, while NumPy vectorization enables efficient attendance calculations. Automated tests and benchmark reports help validate correctness and performance.