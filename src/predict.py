
from pathlib import Path

import joblib
import pandas as pd


# Locate the saved model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.joblib"


def predict_churn(customer_data):
    """Predict customer churn using the saved model."""

    saved_model = joblib.load(MODEL_PATH)

    model = saved_model["model"]
    threshold = saved_model["threshold"]

    customer_df = pd.DataFrame([customer_data])

    churn_probability = model.predict_proba(customer_df)[0][1]

    prediction = int(churn_probability >= threshold)

    result = {
        "prediction": "Churn" if prediction == 1 else "No Churn",
        "churn_probability": round(float(churn_probability), 4),
        "threshold": threshold
    }

    return result


if __name__ == "__main__":

    # Example customer
    customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 80.0,
        "TotalCharges": 160.0
    }

    result = predict_churn(customer)

    print("\nCUSTOMER CHURN PREDICTION")
    print("------------------------")
    print("Prediction:", result["prediction"])
    print("Churn probability:", result["churn_probability"])
    print("Classification threshold:", result["threshold"])
