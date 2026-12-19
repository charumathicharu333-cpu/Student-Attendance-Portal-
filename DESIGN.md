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



\## Day 24 – Hugging Face Transformer Architecture



\### 1. Objective

Generate concise attendance summaries using the Hugging Face FLAN-T5-small sequence-to-sequence Transformer model.



\### 2. Dataset

\- Total records: 60,000

\- Unique students: 4,999

\- Missing values: 0

\- Random seed: 42

\- Synthetic records added: 15,000



\### 3. Architecture

1\. Load external settings from `configs/transformer\_config.json`.

2\. Prepare and validate 60,000 attendance records.

3\. Load the FLAN-T5-small tokenizer and model.

4\. Pin the model revision for reproducibility.

5\. Convert attendance records into text prompts.

6\. Process prompts in batches.

7\. Generate candidate attendance summaries.

8\. Validate generated summaries against original attendance details.

9\. Use factual fallback summaries when model output is invalid.

10\. Save final summaries and benchmark results.



\### 4. Model Configuration

\- Model: `google/flan-t5-small`

\- Framework: PyTorch

\- Library: Hugging Face Transformers

\- Device: CPU

\- Batch size: 32

\- Maximum input length: 96 tokens

\- Maximum new tokens: 24

\- Beam search: 1



\### 5. Performance Results

\- Records processed: 60,000

\- Final summaries: 60,000

\- Empty summaries: 0

\- Model loading time: 2.26 seconds

\- Generation time: 49,399.45 seconds

\- Total pipeline time: 49,402.14 seconds

\- Throughput: 1.21 records/second



\### 6. Validation and Error Handling

The pipeline checks required columns, missing values, empty datasets, invalid batch sizes, unsupported devices and generated output counts. Invalid model candidates are replaced with factual summaries based on the original attendance data.



\### 7. Testing

\- Transformer unit tests: 15 passed.

\- Full project tests: 110 passed.

\- Tests cover prompt creation, summary validation, fallback handling, missing columns, missing values, invalid devices and batch-size errors.



\### 8. Security

\- Model revision is pinned.

\- Configuration is maintained outside Python source code.

\- Bandit security scan: 0 issues identified.

\- Only synthetic student data is used.



\### 9. Output Files

\- `data/attendance/transformer\_outputs.csv`

\- `reports/transformer\_benchmark.json`

\- `configs/transformer\_config.json`



\### 10. Design Considerations

CPU-based Transformer generation is computationally expensive. Candidate validation helps prevent unsupported attendance details from being accepted. Factual fallback summaries ensure every record receives a non-empty summary. The measured throughput reflects this CPU environment and workload.

