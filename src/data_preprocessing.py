from pathlib import Path
import pandas as pd


def load_data(file_path):
    """Load the raw Telco Customer Churn dataset."""
    return pd.read_csv(file_path)


def clean_data(df):
    """Clean the dataset before exploratory analysis and modeling."""

    df = df.copy()

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Replace missing TotalCharges with 0
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Convert Churn labels into binary values
    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    return df


if __name__ == "__main__":
    data_path = Path(__file__).resolve().parent.parent / "data" / "Telco-Customer-Churn.csv"
    df = load_data(data_path)
    df = clean_data(df)

    print("Dataset loaded and cleaned successfully!")
    print("Dataset shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum().sum())
    print("\nChurn distribution:")
    print(df["Churn"].value_counts())
