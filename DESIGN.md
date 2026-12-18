# Day 23 – Student Attendance Regression Model

## 1\. Project Overview

This module uses Scikit-Learn Linear Regression to predict student attendance percentages using synthetic student records.

## 2\. Dataset

* Total records: 55,000
* Training records: 44,000
* Testing records: 11,000
* Random seed: 42

## 3\. Input Features

1. Classes attended
2. Total classes
3. Assignment score
4. Previous attendance

Target: Attendance percentage.

## 4\. Architecture

1. Load external JSON configuration.
2. Generate synthetic attendance records.
3. Validate dataset columns and values.
4. Split data into training and testing datasets.
5. Train Linear Regression.
6. Generate predictions.
7. Calculate evaluation metrics.
8. Save benchmark results as JSON.

## 5\. Evaluation Metrics

* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* Mean Absolute Error (MAE)
* R-squared score (R²)

## 6\. Performance

* Training time: 0.266417 seconds
* Prediction time: 0.001784 seconds
* Total execution time: 0.320274 seconds
* Processing throughput: 171,727.85 records/second

## 7\. Error Handling

The pipeline validates missing files, empty datasets, missing columns, invalid numeric values, attendance ranges and invalid test sizes.

## 8\. Testing

Automated pytest tests cover successful training, missing files, invalid input, edge cases and reproducibility.

## 9\. Security

Only synthetic student data is used. Configuration is maintained outside the Python source code.

## 10\. Future Improvements

* Real attendance dataset integration
* Model persistence
* Attendance prediction API
* Interactive dashboard
* Model monitoring and retraining





\## Day 23 – Sentiment Classification Architecture



\### Objective

Classify student feedback into Positive, Negative, and Neutral

sentiment categories using a Support Vector Machine.



\### Dataset

\- Total records: 55,000

\- Training records: 44,000

\- Testing records: 11,000

\- Missing values: 0

\- Duplicate IDs: 0



\### Architecture

1\. Load settings from configs/sentiment\_config.json.

2\. Generate reproducible synthetic student feedback.

3\. Validate input columns, IDs, labels and text.

4\. Split data using stratified train-test splitting.

5\. Convert text into numerical features using TF-IDF.

6\. Train a Linear Support Vector Classifier.

7\. Evaluate using accuracy, precision, recall and F1-score.

8\. Save model, predictions and benchmark report.



\### Model Configuration

\- Algorithm: LinearSVC

\- Feature extraction: TF-IDF

\- N-grams: Unigrams and bigrams

\- Maximum features: 20,000

\- Maximum iterations: 3,000

\- Random state: 42



\### Performance Results

\- Accuracy: 100.00%

\- Training time: 3.899338 seconds

\- Prediction time: 0.148913 seconds

\- Total execution time: 4.478401 seconds



\### Testing

\- Sentiment tests: 23 passed

\- Input validation tested.

\- Empty feedback tested.

\- Duplicate IDs tested.

\- Missing values tested.

\- Reproducibility tested.

\- Model prediction tested.



\### Design Considerations

The synthetic dataset contains repeated feedback templates.

Therefore, the reported accuracy measures performance on this

controlled dataset and does not establish real-world generalization.

A separate real-world dataset is required for reliable validation.





\## Day 24 – PyTorch MLP Architecture



\- Dataset: MNIST (60,000 training and 10,000 testing records).

\- Input layer: 784 features (28 × 28 image).

\- Hidden layer 1: 128 neurons with ReLU activation.

\- Hidden layer 2: 64 neurons with ReLU activation.

\- Dropout: 0.1.

\- Output layer: 10 classes (digits 0–9).

\- Loss function: CrossEntropyLoss.

\- Optimizer: Adam.

\- Execution device: CPU.

\- Configuration: configs/mlp\_config.json.

\- Model output: models/attendance/mnist\_mlp.pth.

\- Benchmark output: reports/mlp\_benchmark.json.

