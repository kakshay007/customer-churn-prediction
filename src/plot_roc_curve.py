
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score

from data_preprocessing import load_data, clean_data


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.joblib"
OUTPUT_PATH = BASE_DIR / "images" / "roc_curve.png"

# Load and clean data
df = clean_data(load_data(DATA_PATH))

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]

# Recreate the original test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Load trained model
saved = joblib.load(MODEL_PATH)
model = saved["model"]

# Predict churn probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Calculate ROC curve and AUC
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)

# Plot
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"Gradient Boosting (AUC = {auc_score:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Customer Churn Prediction")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300)
plt.close()

print(f"ROC-AUC: {auc_score:.4f}")
print(f"ROC curve saved to: {OUTPUT_PATH}")
