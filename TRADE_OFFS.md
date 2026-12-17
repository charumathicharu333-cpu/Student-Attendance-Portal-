# Day 23 – Design Trade-offs

## 1. Linear Regression

Advantage:
- Simple and interpretable.
- Fast training and prediction.
- Suitable as a baseline regression model.

Limitation:
- Assumes a linear relationship.
- May not capture complex attendance patterns.

## 2. Synthetic Dataset

Advantage:
- Reproducible.
- Safe for development and testing.
- Supports large-scale experiments.

Limitation:
- Synthetic results may not represent real student behaviour.

## 3. Train-Test Split

An 80:20 split provides sufficient training data while retaining an independent test dataset.

## 4. Evaluation Metrics

MSE penalizes larger errors. RMSE provides an error measure in attendance percentage points. MAE provides average absolute error. R² measures explained variance.

## 5. Performance

The pipeline processed 55,000 records with approximately 0.32 seconds total execution time in the recorded run.

Timings depend on hardware and system load.

## 6. Future Improvements

- Compare Linear Regression with Random Forest.
- Use cross-validation.
- Add model persistence.
- Monitor prediction quality.
- Evaluate on real-world data.