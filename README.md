# SMS Spam Classification

An end-to-end NLP classification pipeline that distinguishes legitimate SMS messages (`ham`) from unsolicited messages (`spam`) using TF-IDF feature extraction, stratified cross-validation, and ONNX export for mobile inference.

## 1. Dataset

- **Source:** Almeida, T. & Hidalgo, J. (2011), [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (License: CC BY 4.0)
- **Features:** `message` (SMS text), `label` (`ham` or `spam`)
- **Cleaned size:** 5,158 unique messages after dropping missing values, empty strings, and duplicates
  - `ham`: 4,516 (87.55%)
  - `spam`: 642 (12.45%)

The dataset is not redistributed in this repository; the notebook downloads and extracts it directly from the UCI repository if it is not already present locally.

## 2. Methodology

1. **Data validation & cleaning:** Drop missing rows before string normalization, filter valid class labels, strip whitespace, and remove duplicate messages to prevent leakage across splits.
2. **Exploratory Data Analysis (EDA):** Inspect class imbalance and character-length distributions across `ham` and `spam`.
3. **Stratified train–test split:** 80/20 split (4,126 training / 1,032 held-out test records) preserving class proportions.
4. **Vectorisation & modelling:** Combine `TfidfVectorizer` (unigrams + bigrams, `sublinear_tf=True`, `strip_accents=None` for ONNX compatibility) with three classifiers inside scikit-learn pipelines:
   - Multinomial Naive Bayes
   - Logistic Regression (`class_weight='balanced'`)
   - Linear SVC (`class_weight='balanced'`)
5. **Model selection (5-fold stratified CV):** Rank candidate pipelines strictly on `X_train` using Spam-class F1-score to keep the test set unbiased.
6. **Single held-out evaluation:** Refit only the selected pipeline on full `X_train` and evaluate once on `X_test`.
7. **Export & parity verification:** Save the fitted pipeline in Joblib and ONNX (`opset 17`) formats, wrap with AetherML for mobile deployment, and verify prediction parity between ONNX Runtime and scikit-learn.

## 3. Model Performance

### 5-Fold Stratified Cross-Validation (Training Set)

| Model | Mean Train F1 | Mean Val Spam F1 | Val Std | Mean Accuracy | Train–Val F1 Gap |
|---|---:|---:|---:|---:|---:|
| Linear SVC | 0.9988 | 0.9389 | 0.0124 | 98.52% | 0.0599 |
| **Logistic Regression (Selected)** | **0.9749** | **0.9253** | **0.0124** | **98.13%** | **0.0496** |
| Multinomial Naive Bayes | 0.8856 | 0.8027 | 0.0252 | 95.90% | 0.0829 |

**Why Logistic Regression was selected:** Although Linear SVC scored slightly higher on CV Spam F1 (0.9389 vs 0.9253), Logistic Regression exhibits a smaller train–validation gap and outputs calibrated `[0, 1]` class probabilities natively supported by ONNX and mobile runtimes without custom margin-score handling.

### Final Held-Out Test Evaluation (Logistic Regression)

| Metric | Score |
|---|---:|
| Accuracy | 98.64% |
| Spam Precision | 94.53% |
| Spam Recall | 94.53% |
| Spam F1-score | 94.53% |
| Macro F1-score | 96.88% |

## 4. Project Structure

```text
sms-spam-classification/
├── models/
│   ├── sms_spam_classifier.joblib
│   └── sms_spam_classifier.onnx
├── notebooks/
│   └── sms_spam_classification.ipynb
├── reports/
│   ├── sms_spam_metrics.json
│   ├── sms_spam_model_comparison.csv
│   └── sms_spam_test_predictions.csv
├── .gitignore
└── README.md