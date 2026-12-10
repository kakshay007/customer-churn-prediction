
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.joblib"
OUTPUT_PATH = BASE_DIR / "images" / "feature_importance.png"

saved = joblib.load(MODEL_PATH)
model = saved["model"]

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()
importances = classifier.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

# Remove preprocessing prefixes
importance_df["Feature"] = importance_df["Feature"].str.replace(
    r"^(num|cat)__", "", regex=True
)

# Aggregate one-hot encoded features by original feature
importance_df["Feature"] = importance_df["Feature"].str.replace(
    r"_.*$", "", regex=True
)

importance_df = (
    importance_df.groupby("Feature")["Importance"]
    .sum()
    .sort_values(ascending=True)
)

plt.figure(figsize=(9, 7))
importance_df.plot(kind="barh")

plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.title("Feature Importance - Gradient Boosting")
plt.tight_layout()

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300)
plt.close()

print("Top features:")
print(importance_df.sort_values(ascending=False).head(10))
print(f"\nChart saved to: {OUTPUT_PATH}")
