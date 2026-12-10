
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from data_preprocessing import load_data, clean_data


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.joblib"
OUTPUT_PATH = BASE_DIR / "images" / "confusion_matrix.png"


# --------------------------------------------------
# 2. Load and clean dataset
# --------------------------------------------------

df = clean_data(load_data(DATA_PATH))

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]


# --------------------------------------------------
# 3. Recreate the original test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# 4. Load the trained model
# --------------------------------------------------

saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
threshold = saved_model["threshold"]


# --------------------------------------------------
# 5. Generate predictions
# --------------------------------------------------

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (probabilities >= threshold).astype(int)

cm = confusion_matrix(y_test, predictions)


# --------------------------------------------------
# 6. Plot confusion matrix
# --------------------------------------------------

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)

plt.title(
    f"Customer Churn Confusion Matrix (Threshold = {threshold})"
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()


# --------------------------------------------------
# 7. Save visualization
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Confusion matrix generated successfully!")
print("Confusion matrix:")
print(cm)
print("\nSaved visualization to:", OUTPUT_PATH)
