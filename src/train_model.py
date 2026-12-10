
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_preprocessing import load_data, clean_data


# --------------------------------------------------
# 1. Load and clean the dataset
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.joblib"

df = clean_data(load_data(DATA_PATH))

print("Dataset loaded successfully:", df.shape)


# --------------------------------------------------
# 2. Separate features and target
# --------------------------------------------------

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]

numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    col for col in X.columns
    if col not in numerical_features
]


# --------------------------------------------------
# 3. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# 4. Define preprocessing
# --------------------------------------------------

def create_preprocessor():
    numerical_transformer = StandardScaler()

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore"
    )

    return ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )


# --------------------------------------------------
# 5. Define the four machine learning models
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}


# --------------------------------------------------
# 6. Train and compare models
# --------------------------------------------------

trained_models = {}
results = []

print("\nMODEL COMPARISON (threshold = 0.50)")

for name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", create_preprocessor()),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    trained_models[name] = pipeline

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    })

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))


# --------------------------------------------------
# 7. Optimize Gradient Boosting threshold
# --------------------------------------------------

X_train_sub, X_val, y_train_sub, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

validation_model = Pipeline(steps=[
    ("preprocessor", create_preprocessor()),
    ("classifier", GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ))
])

validation_model.fit(X_train_sub, y_train_sub)

validation_probabilities = validation_model.predict_proba(X_val)[:, 1]

thresholds = [0.30, 0.35, 0.40, 0.45, 0.50]

threshold_results = []

for threshold in thresholds:

    validation_predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_val, validation_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, validation_predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, validation_predictions, zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

print("\nVALIDATION THRESHOLD COMPARISON")
print(threshold_df.to_string(index=False))

best_threshold = float(
    threshold_df.loc[threshold_df["F1 Score"].idxmax(), "Threshold"]
)

print("\nSelected threshold:", best_threshold)


# --------------------------------------------------
# 8. Train final Gradient Boosting model
# --------------------------------------------------

final_model = Pipeline(steps=[
    ("preprocessor", create_preprocessor()),
    ("classifier", GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ))
])

final_model.fit(X_train, y_train)


# --------------------------------------------------
# 9. Evaluate final model on test data
# --------------------------------------------------

test_probabilities = final_model.predict_proba(X_test)[:, 1]

final_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFINAL MODEL EVALUATION")

print("Accuracy:", accuracy_score(y_test, final_predictions))
print("Precision:", precision_score(y_test, final_predictions))
print("Recall:", recall_score(y_test, final_predictions))
print("F1 Score:", f1_score(y_test, final_predictions))
print("ROC-AUC:", roc_auc_score(y_test, test_probabilities))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, final_predictions))


# --------------------------------------------------
# 10. Save the final model and threshold
# --------------------------------------------------

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": final_model,
        "threshold": best_threshold
    },
    MODEL_PATH
)

print("\nFinal model saved successfully!")
print("Saved location:", MODEL_PATH)
