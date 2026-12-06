import json
import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/resource_assignment_dataset.csv"
MODEL_PATH = "output/resource_assignment_model.pkl"
METADATA_PATH = "output/resource_assignment_model_metadata.json"

TARGET = "assignment_suitability"

CATEGORICAL_FEATURES = [
    "task_type",
    "task_complexity",
    "required_role",
    "member_role",
    "experience_level",
]

NUMERIC_FEATURES = [
    "task_effort_hours",
    "story_points",
    "dependency_count",
    "skill_match_score",
    "similar_tasks_completed",
    "historical_completion_rate",
    "current_workload_hours",
    "daily_capacity_hours",
    "available_hours_next_sprint",
    "leave_hours_next_sprint",
    "current_team_assignment_count",
    "utilization_rate",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def main():
    df = pd.read_csv(DATA_PATH)

    missing = [column for column in FEATURES + [TARGET] if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]), CATEGORICAL_FEATURES),
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), NUMERIC_FEATURES),
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "dataset_size": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "positive_class_rate": round(float(y.mean()), 4),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "target": TARGET,
        "data_type": "synthetic",
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "model_name": "Random Forest Classifier"
    }

    os.makedirs("output", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("=" * 65)
    print("RESOURCE ASSIGNMENT ML MODEL EVALUATION")
    print("=" * 65)
    print(json.dumps(metrics, indent=4))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved metadata: {METADATA_PATH}")
    print("\nIMPORTANT: Results are based on synthetic labels, not real assignments.")


if __name__ == "__main__":
    main()
