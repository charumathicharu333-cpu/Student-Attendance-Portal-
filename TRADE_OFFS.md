\# Student Attendance Portal — Trade-Off Analysis



\## 1. Project Overview



This project processes 45,000 synthetic student attendance records using Python, Pandas, and NumPy.



\## 2. Technical Trade-Offs



| Decision | Advantage | Trade-Off |

|---|---|---|

| Pandas | Easy data cleaning and analysis | Uses memory for datasets |

| NumPy | Efficient numerical operations | Requires array-oriented thinking |

| CSV storage | Simple and portable | Less suitable for concurrent database updates |

| JSON configuration | Easy to modify settings | Requires configuration validation |

| Synthetic data | Safe for educational testing | Does not represent real student behavior |

| Local processing | No cloud infrastructure required | Limited to local machine resources |

| Pytest | Repeatable automated testing | Requires maintaining test cases |



\## 3. Performance Measurements



Measured execution results from the latest successful run:



\- Original rows: 45,225

\- Cleaned rows: 45,000

\- Duplicate rows removed: 225

\- Missing values before cleaning: 1,270

\- Missing values after cleaning: 0

\- Memory before: 14.315 MB

\- Memory after: 11.75 MB

\- Execution time: 0.233110 seconds

\- Throughput: 193,041.66 records per second



These are single-run measurements and may vary depending on hardware and system load.



\## 4. Data Quality Decisions



Missing subjects are replaced with `Unknown`.



Missing check-in times are replaced with `Unknown`.



Exact duplicate rows are removed before validation.



This preserves usable attendance records while eliminating incomplete values from the cleaned dataset.



\## 5. Scalability Considerations



The current implementation processes 45,000 records locally using Pandas.



For significantly larger datasets, future improvements could include:

\- Chunk-based CSV processing

\- Database storage

\- Distributed processing

\- Cloud-based data pipelines



\## 6. Limitations



\- Attendance records are synthetic.

\- No live student authentication is implemented.

\- CSV is used instead of a production database.

\- Performance measurements depend on the execution environment.



\## 7. Conclusion



The selected architecture provides a simple, modular, testable solution for processing 45,000 attendance records while maintaining data quality and measuring performance.



