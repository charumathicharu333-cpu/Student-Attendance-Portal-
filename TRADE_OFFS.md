# Day 23 – Design Trade-offs

## 1\. Linear Regression

Advantage:

* Simple and interpretable.
* Fast training and prediction.
* Suitable as a baseline regression model.

Limitation:

* Assumes a linear relationship.
* May not capture complex attendance patterns.

## 2\. Synthetic Dataset

Advantage:

* Reproducible.
* Safe for development and testing.
* Supports large-scale experiments.

Limitation:

* Synthetic results may not represent real student behaviour.

## 3\. Train-Test Split

An 80:20 split provides sufficient training data while retaining an independent test dataset.

## 4\. Evaluation Metrics

MSE penalizes larger errors. RMSE provides an error measure in attendance percentage points. MAE provides average absolute error. R² measures explained variance.

## 5\. Performance

The pipeline processed 55,000 records with approximately 0.32 seconds total execution time in the recorded run.

Timings depend on hardware and system load.

## 6\. Future Improvements

* Compare Linear Regression with Random Forest.
* Use cross-validation.
* Add model persistence.
* Monitor prediction quality.
* Evaluate on real-world data.







\## Day 23 – Sentiment Classification Trade-offs



\### 1. Algorithm Selection

Linear Support Vector Classification (LinearSVC) was selected

because it works efficiently with high-dimensional TF-IDF text data.



Trade-off:

\- LinearSVC is efficient for text classification.

\- It does not directly provide probability estimates.

\- More complex nonlinear models may capture additional patterns

&#x20; but can require more computational resources.



\### 2. Feature Extraction

TF-IDF converts student feedback into numerical features.



Trade-off:

\- Unigrams and bigrams capture individual words and word pairs.

\- Word order and deeper sentence meaning are not fully understood.

\- Maximum feature limits reduce memory consumption but may

&#x20; discard less frequent useful terms.



\### 3. Dataset

A synthetic dataset of 55,000 records was generated.



Trade-off:

\- Reproducible and useful for pipeline testing.

\- Balanced sentiment classes simplify evaluation.

\- Repeated templates can cause data leakage between training

&#x20; and testing sets.

\- Accuracy cannot represent real-world performance.



\### 4. Performance

Observed results:

\- Training time: 3.899338 seconds.

\- Prediction time: 0.148913 seconds.

\- Total execution time: 4.478401 seconds.

\- Accuracy: 100%.



Timings depend on hardware and software configuration.



\### 5. Future Improvements

\- Collect genuine student feedback.

\- Remove duplicate and near-duplicate text.

\- Use group-based splitting to prevent template leakage.

\- Evaluate on an independent real-world dataset.

\- Test multilingual sentiment classification.

\- Monitor model performance after deployment.





\## Day 24 – PyTorch MLP Trade-offs



\### Advantages

\- Simple and lightweight neural network architecture.

\- Achieved 97.25% test accuracy on MNIST.

\- CPU execution avoids GPU dependency.

\- Configuration is maintained outside source code.

\- Model weights are saved for future inference.



\### Limitations

\- MLP does not preserve spatial information as effectively as CNNs.

\- CPU training can be slower than GPU training.

\- Performance depends on hyperparameters and training data.



\### Future Improvements

\- Compare MLP with CNN architecture.

\- Tune learning rate, batch size, and hidden layer sizes.

\- Evaluate inference speed on unseen images.

