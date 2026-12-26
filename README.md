# CodeAlpha Credit Scoring Model

## Project Overview

This project develops machine learning classification models to predict
creditworthiness using the UCI Statlog German Credit dataset.

The models classify applicants into:
- 1: Good credit
- 2: Bad credit

This project was completed as part of the CodeAlpha Machine Learning Internship.

## Dataset

Source: UCI Machine Learning Repository  
Dataset: Statlog (German Credit Data)  
Records: 1,000  
Features: 20  
Training records: 800  
Testing records: 200  

The original dataset contains numerical and categorical features.

## Machine Learning Models

Three classification algorithms were implemented:

1. Logistic Regression
2. Decision Tree
3. Random Forest

## Data Preparation

- Missing-value imputation
- One-hot encoding of categorical variables
- Standard scaling of numerical variables
- Stratified train-test split (80/20)

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Cost-sensitive evaluation

Bad credit (class 2) is treated as the positive class for risk metrics.

## Cost-Sensitive Evaluation

The dataset documentation specifies the following cost matrix:

| Actual / Predicted | Good (1) | Bad (2) |
|---|---:|---:|
| Good (1) | 0 | 1 |
| Bad (2) | 5 | 0 |

The cost of incorrectly classifying a bad-credit applicant as good is
higher than the reverse error.

## Model Results

Results on the held-out test set:

| Model | Accuracy | Bad-credit Recall | ROC-AUC | Total Cost |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.780 | 0.533 | 0.804 | 156 |
| Decision Tree | 0.680 | 0.483 | 0.663 | 188 |
| Random Forest | 0.715 | 0.683 | 0.783 | 133 |

Random Forest achieved the lowest total misclassification cost.
Logistic Regression achieved the highest accuracy and ROC-AUC.

## Project Structure

```text
CodeAlpha_CreditScoringModel/
├── data/
│   ├── german.data
│   ├── german.data-numeric
│   └── german.doc
├── src/
│   └── main.py
├── models/
├── outputs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python src/main.py
```

The trained models are saved in `models/`, while evaluation results
and confusion-matrix plots are saved in `outputs/`.

## Limitations and Ethical Considerations

This is an educational machine learning project, not a production
credit approval system.

The German Credit dataset is historical and has limitations in
representativeness and fairness. Credit decisions can significantly
affect people, so real-world systems require additional validation,
fairness assessment, transparency, and human oversight.

## Author

CodeAlpha Machine Learning Internship Project
