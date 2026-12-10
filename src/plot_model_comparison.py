
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "images" / "model_comparison.png"

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting"
    ],
    "Accuracy": [0.805536, 0.798439, 0.802697, 0.804116],
    "Precision": [0.657233, 0.634731, 0.671429, 0.673759],
    "Recall": [0.558824, 0.566845, 0.502674, 0.508021],
    "F1 Score": [0.604046, 0.598870, 0.574924, 0.579268],
    "ROC-AUC": [0.842135, 0.829726, 0.842230, 0.845209]
})

metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

plot_data = results.set_index("Model")[metrics]

ax = plot_data.plot(kind="bar", figsize=(11, 6))

ax.set_title("Model Performance Comparison")
ax.set_ylabel("Score")
ax.set_xlabel("Model")
ax.set_ylim(0, 1)
ax.legend(title="Metric")

plt.xticks(rotation=15, ha="right")
plt.tight_layout()

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300)
plt.close()

print("Model comparison chart generated successfully!")
print(f"Saved to: {OUTPUT_PATH}")
