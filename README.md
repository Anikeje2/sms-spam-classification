# SMS Spam Classification

## 1. Project Overview

This project develops a machine learning system for classifying SMS messages as either **Spam** or **Ham (Legitimate)**.

The objective is to build and evaluate text classification models capable of identifying unwanted messages using Natural Language Processing (NLP) techniques.

## 2. Dataset

The project uses the SMS Spam Collection dataset obtained through Kaggle.

- Dataset: [SMS Spam Collection](https://www.kaggle.com/datasets)
- Original research dataset: UCI SMS Spam Collection
- Target variable: `label`
- Input variable: `message`
- Classes: Ham and Spam

The dataset must be downloaded separately. It is not redistributed in this repository.

## 3. Methodology

The project follows these main stages:

1. Data loading and inspection.
2. Data cleaning and duplicate removal.
3. Exploratory Data Analysis (EDA).
4. Stratified train-test splitting.
5. Text vectorisation using TF-IDF.
6. Training and evaluation of machine learning classifiers.
7. Model comparison.
8. Model export and inference verification.

## 4. Machine Learning Models

Three classification algorithms were evaluated:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Classifier (Linear SVC)

## 5. Model Performance

The initial held-out test-set comparison produced the following results:

| Model | Accuracy | Spam F1-score |
|---|---:|---:|
| Linear SVC | 98.93% | 95.62% |
| Logistic Regression | 98.64% | 94.53% |
| Multinomial Naive Bayes | 96.22% | 82.03% |

Linear SVC achieved the highest initial test-set performance.

A five-fold stratified cross-validation analysis was also conducted to examine model generalisation and potential overfitting.

## 6. Project Structure

```text
sms-spam-classification/
│
├── data/
├── models/
│   └── sms_spam_classifier.joblib
├── notebooks/
│   └── sms_spam_classification.ipynb
├── reports/
│   └── sms_spam_model_comparison.csv
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/Anikeje2/sms-spam-classification.git
```

Navigate into the project directory:

```bash
cd sms-spam-classification
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset separately and place it in the `data/` directory before running the notebook. The notebook's dataset path may need to be adjusted for the local environment.

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook

## 9. Limitations

The evaluation results depend on the dataset and experimental setup. The observed difference between training and validation performance indicates that some overfitting may be present.

Further work could include hyperparameter optimisation, external validation, and deployment through a web application.

## 10. Author

Machine Learning and Data Science Project

