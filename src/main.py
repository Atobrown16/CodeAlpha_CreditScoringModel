import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "german.data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

COLUMNS = [
    "checking_account", "duration", "credit_history", "purpose",
    "credit_amount", "savings_account", "employment_since",
    "installment_rate", "personal_status_sex", "other_debtors",
    "residence_since", "property", "age", "other_installment_plans",
    "housing", "existing_credits", "job", "people_liable",
    "telephone", "foreign_worker", "credit_risk"
]

def main():
    print("=" * 65)
    print("CODEALPHA CREDIT SCORING MODEL")
    print("=" * 65)

    data = pd.read_csv(DATA_PATH, sep=r"\s+", header=None, names=COLUMNS)

    X = data.drop(columns=["credit_risk"])
    y = data["credit_risk"].astype(int)

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"\nDataset: {len(data)} applicants")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print("Target: 1 = Good credit, 2 = Bad credit")
    print("Positive class for risk metrics: 2 (Bad credit)")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=10, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    }

    # Rows are actual classes [1, 2]; columns are predicted classes [1, 2].
    cost_matrix = [[0, 1], [5, 0]]

    results = []
    fitted_models = {}

    for name, classifier in models.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)
        classes = list(pipeline.named_steps["classifier"].classes_)
        bad_class_index = classes.index(2)
        bad_probabilities = probabilities[:, bad_class_index]

        matrix = confusion_matrix(y_test, predictions, labels=[1, 2])
        total_cost = sum(
            matrix[row][col] * cost_matrix[row][col]
            for row in range(2) for col in range(2)
        )

        metrics = {
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision_bad": precision_score(
                y_test, predictions, pos_label=2, zero_division=0
            ),
            "recall_bad": recall_score(
                y_test, predictions, pos_label=2, zero_division=0
            ),
            "f1_bad": f1_score(
                y_test, predictions, pos_label=2, zero_division=0
            ),
            "roc_auc": roc_auc_score(
                (y_test == 2).astype(int), bad_probabilities
            ),
            "total_misclassification_cost": int(total_cost),
            "average_cost_per_applicant": float(total_cost / len(y_test))
        }

        results.append(metrics)
        fitted_models[name] = pipeline

        print("\nConfusion matrix (actual rows, predicted columns):")
        print(matrix)
        print("\nClassification report:")
        print(classification_report(
            y_test, predictions, labels=[1, 2],
            target_names=["Good credit", "Bad credit"],
            zero_division=0
        ))
        print("Evaluation:", metrics)

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Good (1)", "Bad (2)"]
        )
        display.plot(cmap="Blues", values_format="d")
        plt.title(f"{name} - Confusion Matrix")
        plt.tight_layout()
        filename = name.lower().replace(" ", "_") + "_confusion_matrix.png"
        plt.savefig(OUTPUT_DIR / filename, dpi=150)
        plt.close()

        joblib.dump(pipeline, MODEL_DIR / (
            name.lower().replace(" ", "_") + ".joblib"
        ))

    results_df = pd.DataFrame(results).sort_values(
        by=["total_misclassification_cost", "f1_bad"],
        ascending=[True, False]
    )
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    best_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_name]
    joblib.dump(best_model, MODEL_DIR / "best_credit_scoring_model.joblib")

    summary = {
        "dataset_records": len(data),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "target_labels": {"1": "Good credit", "2": "Bad credit"},
        "positive_class": 2,
        "cost_matrix": cost_matrix,
        "best_model_by_cost": best_name,
        "model_results": results
    }

    with open(OUTPUT_DIR / "evaluation_summary.json", "w") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)
    print(results_df.to_string(index=False))
    print(f"\nBest model by total misclassification cost: {best_name}")
    print("\nSaved evaluation files in outputs/")
    print("Saved trained models in models/")
    print("\nCREDIT SCORING MODEL COMPLETED SUCCESSFULLY")

if __name__ == "__main__":
    main()
