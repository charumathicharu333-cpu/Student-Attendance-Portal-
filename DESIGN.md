# Day 23 – Student Attendance Regression Model

## 1. Project Overview

This module uses Scikit-Learn Linear Regression to predict student attendance percentages using synthetic student records.

## 2. Dataset

- Total records: 55,000
- Training records: 44,000
- Testing records: 11,000
- Random seed: 42

## 3. Input Features

1. Classes attended
2. Total classes
3. Assignment score
4. Previous attendance

Target: Attendance percentage.

## 4. Architecture

1. Load external JSON configuration.
2. Generate synthetic attendance records.
3. Validate dataset columns and values.
4. Split data into training and testing datasets.
5. Train Linear Regression.
6. Generate predictions.
7. Calculate evaluation metrics.
8. Save benchmark results as JSON.

## 5. Evaluation Metrics

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R-squared score (R²)

## 6. Performance

- Training time: 0.266417 seconds
- Prediction time: 0.001784 seconds
- Total execution time: 0.320274 seconds
- Processing throughput: 171,727.85 records/second

## 7. Error Handling

The pipeline validates missing files, empty datasets, missing columns, invalid numeric values, attendance ranges and invalid test sizes.

## 8. Testing

Automated pytest tests cover successful training, missing files, invalid input, edge cases and reproducibility.

## 9. Security

Only synthetic student data is used. Configuration is maintained outside the Python source code.

## 10. Future Improvements

- Real attendance dataset integration
- Model persistence
- Attendance prediction API
- Interactive dashboard
- Model monitoring and retraining